"""Connect 4 web game with a Player vs Player mode and a Player vs Bot mode.

This module holds the whole Python side of the game: the board rules,
the bot (random for "easy", minimax with alpha-beta pruning for "medium"
and "hard"), and the small Flask JSON API used by the browser page in
``templates/`` and ``static/``.

Run ``python connect4.py`` and open http://127.0.0.1:5000 in a browser.

The grid is a list of ROWS lists, each holding COLUMNS cells. Row 0 is
the TOP row and row ROWS - 1 is the bottom row. A cell is EMPTY,
PLAYER_ONE or PLAYER_TWO.
"""

import random
from typing import Any, Iterator, Optional

from flask import Flask, jsonify, render_template, request
from flask.typing import ResponseReturnValue

ROWS = 6
COLUMNS = 7
WIN_LENGTH = 4
EMPTY = 0
PLAYER_ONE = 1
PLAYER_TWO = 2
PLAYERS = (PLAYER_ONE, PLAYER_TWO)
CELL_VALUES = (EMPTY, PLAYER_ONE, PLAYER_TWO)

# (row step, column step): horizontal, vertical, diagonal down-right,
# diagonal up-right.
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (-1, 1))

# Difficulty -> search depth. Depth 0 means "random, but take a win or
# block a loss" instead of a minimax search.
DIFFICULTY_DEPTH = {"easy": 0, "medium": 3, "hard": 5}
DEFAULT_DIFFICULTY = "medium"
RANDOM_PLAY_DEPTH = 0

WIN_SCORE = 1_000_000
CENTRE_COLUMN = COLUMNS // 2
CENTRE_PIECE_SCORE = 3
FOUR_IN_WINDOW_SCORE = 100
THREE_IN_WINDOW_SCORE = 5
TWO_IN_WINDOW_SCORE = 2
OPPONENT_THREE_SCORE = -6

# Searching centre columns first prunes more branches and plays better.
COLUMN_ORDER = sorted(range(COLUMNS), key=lambda col: abs(col - CENTRE_COLUMN))

HTTP_BAD_REQUEST = 400
DEBUG_MODE = True

Grid = list[list[int]]
Cell = tuple[int, int]
WinningLine = tuple[int, list[Cell]]


def get_opponent(player: int) -> int:
    """Return the player who moves after ``player``."""
    return PLAYER_TWO if player == PLAYER_ONE else PLAYER_ONE


def is_plain_int(value: Any) -> bool:
    """Return True if ``value`` is an int but not a bool.

    JSON ``true``/``false`` arrive as Python bools, which are a subclass
    of int, so they must be rejected explicitly.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def create_grid() -> Grid:
    """Return a new grid with every cell EMPTY."""
    return [[EMPTY] * COLUMNS for _ in range(ROWS)]


class Board:
    """A Connect 4 board that can drop pieces and detect wins and draws."""

    def __init__(self, grid: Optional[Grid] = None) -> None:
        """Create an empty board, or a board copied from ``grid``."""
        if grid is None:
            self.grid = create_grid()
        else:
            self.grid = [row[:] for row in grid]

    @staticmethod
    def is_valid_grid(grid: Any) -> bool:
        """Check that ``grid`` is a ROWS x COLUMNS list of cell values."""
        if not isinstance(grid, list) or len(grid) != ROWS:
            return False
        return all(Board._is_valid_row(row) for row in grid)

    @staticmethod
    def _is_valid_row(row: Any) -> bool:
        """Check that ``row`` is a list of COLUMNS valid cell values."""
        if not isinstance(row, list) or len(row) != COLUMNS:
            return False
        return all(
            value in CELL_VALUES and not isinstance(value, bool)
            for value in row
        )

    def copy(self) -> "Board":
        """Return an independent copy of this board."""
        return Board(self.grid)

    def to_list(self) -> Grid:
        """Return the grid as a fresh nested list, ready for JSON."""
        return [row[:] for row in self.grid]

    def valid_moves(self) -> list[int]:
        """Return the columns that still have room, left to right."""
        return [col for col in range(COLUMNS) if self.grid[0][col] == EMPTY]

    def is_valid_move(self, column: Any) -> bool:
        """Return True if ``column`` is an in-range column with room."""
        if not is_plain_int(column) or not 0 <= column < COLUMNS:
            return False
        return self.grid[0][column] == EMPTY

    def drop_piece(self, column: Any, player: int) -> Optional[int]:
        """Drop ``player``'s piece into ``column``.

        Returns the row the piece landed in, or None if the move is
        illegal (not an integer, out of range, or the column is full).
        """
        if not self.is_valid_move(column):
            return None
        row = self._lowest_empty_row(column)
        self.grid[row][column] = player
        return row

    def _lowest_empty_row(self, column: int) -> int:
        """Return the lowest empty row in a column known to have room."""
        for row in range(ROWS - 1, -1, -1):
            if self.grid[row][column] == EMPTY:
                return row
        raise ValueError(f"Column {column} is full.")

    def remove_piece(self, row: int, column: int) -> None:
        """Empty one cell again; used by the bot to undo a trial move."""
        self.grid[row][column] = EMPTY

    def winning_line(self) -> Optional[WinningLine]:
        """Return (player, cells) for the first four in a row, else None.

        Cells are scanned top-left to bottom-right, and directions in
        DIRECTIONS order, so the same board always reports the same line.
        """
        for row in range(ROWS):
            for column in range(COLUMNS):
                player = self.grid[row][column]
                if player == EMPTY:
                    continue
                for direction in DIRECTIONS:
                    cells = line_cells(row, column, direction)
                    if self._is_owned_line(cells, player):
                        return player, cells
        return None

    def _is_owned_line(self, cells: list[Cell], player: int) -> bool:
        """Return True if every cell is on the board and owned by player."""
        return all(
            is_on_board(row, column) and self.grid[row][column] == player
            for row, column in cells
        )

    def is_full(self) -> bool:
        """Return True if no column can take another piece."""
        return not self.valid_moves()


def is_on_board(row: int, column: int) -> bool:
    """Return True if (row, column) lies inside the grid."""
    return 0 <= row < ROWS and 0 <= column < COLUMNS


def line_cells(row: int, column: int, direction: Cell) -> list[Cell]:
    """Return the WIN_LENGTH cells starting at (row, column) in direction."""
    row_step, column_step = direction
    return [
        (row + row_step * i, column + column_step * i)
        for i in range(WIN_LENGTH)
    ]


def score_window(window: list[int], bot_player: int) -> int:
    """Score one WIN_LENGTH-long window from the bot's point of view."""
    mine = window.count(bot_player)
    theirs = window.count(get_opponent(bot_player))
    empty = window.count(EMPTY)
    if mine and theirs:
        return 0
    if mine == WIN_LENGTH:
        return FOUR_IN_WINDOW_SCORE
    if mine == WIN_LENGTH - 1 and empty == 1:
        return THREE_IN_WINDOW_SCORE
    if mine == WIN_LENGTH - 2 and empty == 2:
        return TWO_IN_WINDOW_SCORE
    if theirs == WIN_LENGTH - 1 and empty == 1:
        return OPPONENT_THREE_SCORE
    return 0


def iter_windows(grid: Grid) -> Iterator[list[int]]:
    """Yield every horizontal, vertical and diagonal window on the grid."""
    for row in range(ROWS):
        for column in range(COLUMNS):
            for direction in DIRECTIONS:
                cells = line_cells(row, column, direction)
                end_row, end_column = cells[-1]
                if is_on_board(end_row, end_column):
                    yield [grid[r][c] for r, c in cells]


def evaluate_board(board: Board, bot_player: int) -> int:
    """Return a heuristic score of the board for ``bot_player``."""
    centre = [board.grid[row][CENTRE_COLUMN] for row in range(ROWS)]
    score = centre.count(bot_player) * CENTRE_PIECE_SCORE
    for window in iter_windows(board.grid):
        score += score_window(window, bot_player)
    return score


def win_score(winner: int, depth: int, bot_player: int) -> int:
    """Return the minimax score of a finished game.

    Adding the remaining depth makes the bot prefer faster wins and
    slower losses.
    """
    if winner == bot_player:
        return WIN_SCORE + depth
    return -(WIN_SCORE + depth)


def minimax(board: Board, depth: int, alpha: float, beta: float,
            maximizing: bool, bot_player: int) -> tuple[Optional[int], float]:
    """Search ``depth`` moves ahead and return (best column, score)."""
    result = board.winning_line()
    if result:
        return None, win_score(result[0], depth, bot_player)

    valid = board.valid_moves()
    moves = [col for col in COLUMN_ORDER if col in valid]
    if not moves:
        return None, 0
    if depth == 0:
        return None, evaluate_board(board, bot_player)

    if maximizing:
        return maximize(board, moves, depth, alpha, beta, bot_player)
    return minimize(board, moves, depth, alpha, beta, bot_player)


def maximize(board: Board, moves: list[int], depth: int, alpha: float,
             beta: float, bot_player: int) -> tuple[int, float]:
    """Try each of the bot's moves and keep the highest-scoring one."""
    best_score = -float("inf")
    best_column = moves[0]
    for column in moves:
        row = board.drop_piece(column, bot_player)
        _, score = minimax(board, depth - 1, alpha, beta, False, bot_player)
        board.remove_piece(row, column)
        if score > best_score:
            best_score, best_column = score, column
        alpha = max(alpha, best_score)
        if alpha >= beta:
            break
    return best_column, best_score


def minimize(board: Board, moves: list[int], depth: int, alpha: float,
             beta: float, bot_player: int) -> tuple[int, float]:
    """Try each of the opponent's moves and keep the lowest-scoring one."""
    opponent = get_opponent(bot_player)
    best_score = float("inf")
    best_column = moves[0]
    for column in moves:
        row = board.drop_piece(column, opponent)
        _, score = minimax(board, depth - 1, alpha, beta, True, bot_player)
        board.remove_piece(row, column)
        if score < best_score:
            best_score, best_column = score, column
        beta = min(beta, best_score)
        if alpha >= beta:
            break
    return best_column, best_score


def find_immediate_win(board: Board, player: int) -> Optional[int]:
    """Return a column that wins at once for ``player``, or None."""
    for column in board.valid_moves():
        trial = board.copy()
        trial.drop_piece(column, player)
        result = trial.winning_line()
        if result and result[0] == player:
            return column
    return None


def get_easy_move(board: Board, bot_player: int) -> int:
    """Win if possible, otherwise block the opponent, otherwise random."""
    winning_column = find_immediate_win(board, bot_player)
    if winning_column is not None:
        return winning_column
    blocking_column = find_immediate_win(board, get_opponent(bot_player))
    if blocking_column is not None:
        return blocking_column
    return random.choice(board.valid_moves())


def get_computer_move(board: Board, bot_player: int,
                      difficulty: str = DEFAULT_DIFFICULTY) -> Optional[int]:
    """Pick a column for the bot. Returns None if the board is full."""
    if not board.valid_moves():
        return None

    depth = DIFFICULTY_DEPTH.get(
        difficulty, DIFFICULTY_DEPTH[DEFAULT_DIFFICULTY]
    )
    if depth == RANDOM_PLAY_DEPTH:
        return get_easy_move(board, bot_player)

    column, _ = minimax(
        board.copy(), depth, -float("inf"), float("inf"), True, bot_player
    )
    return column


def error_response(message: str,
                   status: int = HTTP_BAD_REQUEST) -> ResponseReturnValue:
    """Return a JSON error reply with the given HTTP status."""
    return jsonify({"error": message}), status


def result_response(board: Board, row: Optional[int] = None,
                    column: Optional[int] = None) -> ResponseReturnValue:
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


def read_request_data() -> dict[str, Any]:
    """Return the request's JSON object, or {} if it is missing or bad."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def read_board(data: dict[str, Any]) -> Optional[Board]:
    """Return a Board built from ``data["board"]``, or None if invalid."""
    grid = data.get("board")
    if not Board.is_valid_grid(grid):
        return None
    return Board(grid)


def is_valid_player(player: Any) -> bool:
    """Return True if ``player`` is PLAYER_ONE or PLAYER_TWO."""
    return is_plain_int(player) and player in PLAYERS


def is_valid_difficulty(difficulty: Any) -> bool:
    """Return True if ``difficulty`` names one of the bot levels."""
    return isinstance(difficulty, str) and difficulty in DIFFICULTY_DEPTH


def is_game_over(board: Board) -> bool:
    """Return True if someone has won or the board is full."""
    return board.winning_line() is not None or board.is_full()


def index() -> ResponseReturnValue:
    """Serve the single page that contains both game modes."""
    return render_template("index.html")


def play_human_move() -> ResponseReturnValue:
    """Apply a human move. Used by both the 2-player and the bot mode."""
    data = read_request_data()
    board = read_board(data)
    column, player = data.get("column"), data.get("player")
    if board is None:
        return error_response("Invalid board.")
    if not is_valid_player(player):
        return error_response("Invalid player.")
    if is_game_over(board):
        return error_response("Game is already over.")

    row = board.drop_piece(column, player)
    if row is None:
        return error_response("That column is full or invalid.")
    return result_response(board, row, column)


def play_bot_move() -> ResponseReturnValue:
    """Let the bot pick and play a move."""
    data = read_request_data()
    board = read_board(data)
    player = data.get("player", PLAYER_TWO)
    difficulty = data.get("difficulty", DEFAULT_DIFFICULTY)
    if board is None:
        return error_response("Invalid board.")
    if not is_valid_player(player):
        return error_response("Invalid player.")
    if not is_valid_difficulty(difficulty):
        return error_response("Invalid difficulty.")
    if is_game_over(board):
        return error_response("Game is already over.")

    column = get_computer_move(board, player, difficulty)
    row = board.drop_piece(column, player)
    return result_response(board, row, column)


def create_app() -> Flask:
    """Create the Flask app and register the page and API routes."""
    app = Flask(__name__)
    app.add_url_rule("/", view_func=index, methods=["GET"])
    app.add_url_rule("/api/move", view_func=play_human_move,
                     methods=["POST"])
    app.add_url_rule("/api/bot", view_func=play_bot_move, methods=["POST"])
    return app


def main() -> None:
    """Start the local web server that hosts the game."""
    app = create_app()
    app.run(debug=DEBUG_MODE)


if __name__ == "__main__":
    main()
