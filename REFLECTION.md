# Reflection: PEP 8 Refactoring of My Connect 4 Game

When I ran flake8 on my original project (main.py, routes.py and the game
package), it reported 10 issues. After refactoring, `flake8 connect4.py`
reports 0. The most common issue was E501, lines longer than 79
characters (6 of the 10). The other 4 were F401 unused imports.

My three most important changes were these. First, I replaced magic
numbers with named constants such as WIN_LENGTH, PLAYER_ONE and
THREE_IN_WINDOW_SCORE, so the bot's scoring now explains itself instead of
showing bare values like 5 or -6. Second, I split long functions into
single-purpose ones. The minimax search became minimax(), maximize() and
minimize(), and the request checks became small helpers like
is_valid_player() and is_game_over(), so each function can be read on its
own. Third, I renamed short variables such as g, r, c and p to grid, row,
column and player, and gave every function a docstring, which makes the
logic readable without guessing. While adding the input checks I also
found two requests that crashed my original server with an error 500, and
these now return a clear error message instead.

The rule I found hardest was the 79-character limit. Type hints make
function signatures long, so the minimax functions needed careful line
breaks that still looked tidy.

If a classmate wanted to add a "play again" feature, the new structure
would help because the rules are separated from the game flow.
create_grid() gives a fresh board, is_game_over() tells them when a round
ends, and get_computer_move() works for any difficulty, so they could
loop over these in main() without touching the win detection or the AI.
I checked that the refactor kept behaviour the same with 20 automated
tests, including ones that compare the bot's moves with my original code.
