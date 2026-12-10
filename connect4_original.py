# connect4_original.py
# The original project spreads its Python code over five files (kept
# untouched and runnable in original_project/). Each file is copied
# below exactly as written, between BEGIN/END marker comments.

# ===== BEGIN original file: main.py =====
"""Entry point: run `python main.py` and open http://127.0.0.1:5000"""

from flask import Flask

from routes import bp


def create_app():
    app = Flask(__name__)
    app.register_blueprint(bp)
    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
# ===== END original file: main.py =====

# ===== BEGIN original file: routes.py =====
"""HTTP routes: a small JSON API plus the single HTML page."""

from flask import Blueprint, jsonify, render_template, request

from game import DIFFICULTY_DEPTH, P1, P2, Board, choose_move, other

bp = Blueprint("connect4", __name__)


def _error(message, status=400):
    return jsonify({"error": message}), status


def _result(board, row=None, column=None):
    """Build the JSON reply describing the board after a move."""
    win = board.winning_line()
    return jsonify(
        {
            "board": board.to_list(),
            "row": row,
            "column": column,
            "winner": win[0] if win else None,
            "line": [list(cell) for cell in win[1]] if win else [],
            "draw": win is None and board.is_full(),
        }
    )


def _read_board(data):
    grid = data.get("board")
    if not Board.is_valid_grid(grid):
        return None
    return Board(grid)


@bp.get("/")
def index():
    return render_template("index.html")


@bp.post("/api/move")
def move():
    """Apply a human move. Used by both the 2-player and the bot mode."""
    data = request.get_json(silent=True) or {}
    board = _read_board(data)
    column, player = data.get("column"), data.get("player")
    if board is None:
        return _error("Invalid board.")
    if player not in (P1, P2):
        return _error("Invalid player.")
    if board.winning_line() or board.is_full():
        return _error("Game is already over.")

    row = board.drop(column, player)
    if row is None:
        return _error("That column is full or invalid.")
    return _result(board, row, column)


@bp.post("/api/bot")
def bot_move():
    """Let the bot pick and play a move."""
    data = request.get_json(silent=True) or {}
    board = _read_board(data)
    player = data.get("player", P2)
    difficulty = data.get("difficulty", "medium")
    if board is None:
        return _error("Invalid board.")
    if player not in (P1, P2):
        return _error("Invalid player.")
    if difficulty not in DIFFICULTY_DEPTH:
        return _error("Invalid difficulty.")
    if board.winning_line() or board.is_full():
        return _error("Game is already over.")

    column = choose_move(board, player, difficulty)
    row = board.drop(column, player)
    return _result(board, row, column)
# ===== END original file: routes.py =====

# ===== BEGIN original file: game/__init__.py =====
"""Game logic package for Connect 4."""

from .board import COLS, EMPTY, P1, P2, ROWS, Board, other
from .bot import DIFFICULTY_DEPTH, choose_move

__all__ = [
    "Board",
    "COLS",
    "ROWS",
    "EMPTY",
    "P1",
    "P2",
    "other",
    "choose_move",
    "DIFFICULTY_DEPTH",
]
# ===== END original file: game/__init__.py =====

# ===== BEGIN original file: game/board.py =====
"""Board rules for Connect 4.

The grid is a list of ROWS lists, each with COLS cells.
Row 0 is the TOP row, row ROWS-1 is the bottom row.
A cell is EMPTY (0), P1 (1) or P2 (2).
"""

ROWS = 6
COLS = 7
EMPTY, P1, P2 = 0, 1, 2

# (row step, col step): horizontal, vertical, diagonal down-right, diagonal up-right
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (-1, 1))


def other(player):
    """Return the opponent of `player`."""
    return P2 if player == P1 else P1


class Board:
    def __init__(self, grid=None):
        if grid is None:
            self.grid = [[EMPTY] * COLS for _ in range(ROWS)]
        else:
            self.grid = [row[:] for row in grid]

    # ---------- helpers ----------
    @staticmethod
    def is_valid_grid(grid):
        """Check that `grid` looks like a legal 6x7 board with values 0/1/2."""
        if not isinstance(grid, list) or len(grid) != ROWS:
            return False
        for row in grid:
            if not isinstance(row, list) or len(row) != COLS:
                return False
            if any(v not in (EMPTY, P1, P2) or isinstance(v, bool) for v in row):
                return False
        return True

    def copy(self):
        return Board(self.grid)

    def to_list(self):
        return [row[:] for row in self.grid]

    # ---------- moves ----------
    def valid_moves(self):
        return [c for c in range(COLS) if self.grid[0][c] == EMPTY]

    def drop(self, col, player):
        """Drop a piece in `col`. Returns the row it landed in, or None if illegal."""
        if not isinstance(col, int) or not 0 <= col < COLS:
            return None
        for row in range(ROWS - 1, -1, -1):
            if self.grid[row][col] == EMPTY:
                self.grid[row][col] = player
                return row
        return None

    def undo(self, row, col):
        self.grid[row][col] = EMPTY

    # ---------- game state ----------
    def winning_line(self):
        """Return (player, [(r, c) x4]) for the first four-in-a-row, else None."""
        g = self.grid
        for r in range(ROWS):
            for c in range(COLS):
                p = g[r][c]
                if p == EMPTY:
                    continue
                for dr, dc in DIRECTIONS:
                    cells = [(r + dr * i, c + dc * i) for i in range(4)]
                    if all(
                        0 <= rr < ROWS and 0 <= cc < COLS and g[rr][cc] == p
                        for rr, cc in cells
                    ):
                        return p, cells
        return None

    def is_full(self):
        return not self.valid_moves()
# ===== END original file: game/board.py =====

# ===== BEGIN original file: game/bot.py =====
"""Connect 4 bot using minimax with alpha-beta pruning."""

import random

from .board import COLS, EMPTY, P1, P2, ROWS, Board, other

WIN_SCORE = 1_000_000

# difficulty -> search depth (0 means "random, but take a win / block a loss")
DIFFICULTY_DEPTH = {"easy": 0, "medium": 3, "hard": 5}

# Try centre columns first: better pruning and stronger play.
COLUMN_ORDER = sorted(range(COLS), key=lambda c: abs(c - COLS // 2))


def _score_window(window, bot):
    opp = other(bot)
    mine = window.count(bot)
    theirs = window.count(opp)
    empty = window.count(EMPTY)
    if mine and theirs:
        return 0
    if mine == 4:
        return 100
    if mine == 3 and empty == 1:
        return 5
    if mine == 2 and empty == 2:
        return 2
    if theirs == 3 and empty == 1:
        return -6
    return 0


def evaluate(board, bot):
    """Heuristic score of the board from the bot's point of view."""
    g = board.grid
    score = 0

    # Prefer the centre column.
    centre = [g[r][COLS // 2] for r in range(ROWS)]
    score += centre.count(bot) * 3

    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (-1, 1)):
                end_r, end_c = r + dr * 3, c + dc * 3
                if 0 <= end_r < ROWS and 0 <= end_c < COLS:
                    window = [g[r + dr * i][c + dc * i] for i in range(4)]
                    score += _score_window(window, bot)
    return score


def _minimax(board, depth, alpha, beta, maximizing, bot):
    result = board.winning_line()
    if result:
        # Prefer faster wins / slower losses via `depth`.
        return None, (WIN_SCORE + depth) if result[0] == bot else -(WIN_SCORE + depth)

    moves = [c for c in COLUMN_ORDER if c in board.valid_moves()]
    if not moves:
        return None, 0
    if depth == 0:
        return None, evaluate(board, bot)

    player = bot if maximizing else other(bot)
    best_col = moves[0]

    if maximizing:
        best = -float("inf")
        for col in moves:
            row = board.drop(col, player)
            _, score = _minimax(board, depth - 1, alpha, beta, False, bot)
            board.undo(row, col)
            if score > best:
                best, best_col = score, col
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best_col, best

    best = float("inf")
    for col in moves:
        row = board.drop(col, player)
        _, score = _minimax(board, depth - 1, alpha, beta, True, bot)
        board.undo(row, col)
        if score < best:
            best, best_col = score, col
        beta = min(beta, best)
        if alpha >= beta:
            break
    return best_col, best


def _immediate(board, player):
    """Return a column that wins immediately for `player`, or None."""
    for col in board.valid_moves():
        test = board.copy()
        test.drop(col, player)
        result = test.winning_line()
        if result and result[0] == player:
            return col
    return None


def choose_move(board, bot_player, difficulty="medium"):
    """Pick a column for the bot. Returns None if the board is full."""
    moves = board.valid_moves()
    if not moves:
        return None

    depth = DIFFICULTY_DEPTH.get(difficulty, DIFFICULTY_DEPTH["medium"])

    if depth == 0:
        win = _immediate(board, bot_player)
        if win is not None:
            return win
        block = _immediate(board, other(bot_player))
        if block is not None:
            return block
        return random.choice(moves)

    col, _ = _minimax(board.copy(), depth, -float("inf"), float("inf"), True, bot_player)
    return col
# ===== END original file: game/bot.py =====
