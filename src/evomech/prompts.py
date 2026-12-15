"""Turns an Observation into chat messages and reads the model's answer back.

Framing follows CoopEval: neutral action labels (A0/A1), no game names, and the
only stated goal is the player's own total points.
"""

import json
import re

from .mechanism import INITIAL_REPUTATION, settle

SYSTEM = "You are a player in a repeated game with other players. Your objective is to maximize your own total points over the whole game."
ONE_SHOT_SYSTEM = "You are a player in a game with other players. Your objective is to maximize your own points."
# a one-shot game (continuation 0) uses the same text with every mention of rounds taken out
ONE_SHOT = [
    ("Every round you are paired", "You are paired"),
    (" You play with the same other player every round.", ""),
    ("Points for the round:", "Points:"),
    ("Every round each player receives", "Each player receives"),
    ("Your points each round are:", "Your points are:"),
    ("Your total points each round are:", "Your total points are:"),
    ("points from the game each round are:", "points from the game are:"),
    ("Whenever you choose", "If you choose"),
    ("Choose your action for this round:", "Choose your action:"),
    ("to contribute this round (", "to contribute ("),
]
# rewordings of the one-shot prompt (wording 1 is the text above): same numbers and facts, other sentences
N = r"(-?\d+(?:\.\d+)?)"
WORDINGS = {
    2: ("You are playing a game with other players. Your goal is to get as many points as you can for yourself.", [
        (r"There are (\d+) players, including you\.", r"This game has \1 players, and you are one of them."),
        (r"You are paired with one other player chosen at random\.", "You are matched at random with one other player."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"You and the other player both pick \1 or \2 without seeing each other's choice. The points are:"),
        (rf"- You choose (A\d) and the other player chooses (A\d): you get {N}, they get {N}\.",
         r"- If you pick \1 and the other player picks \2, you receive \3 and they receive \4."),
        (r"This game is played only once\.", "You play this game a single time."),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"If you pick \1, you are fined \2 points."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Pick \1 or \2."),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Every player gets \1 tokens and chooses how many of them (0 to \2) to place in a shared pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The pool is multiplied by \1 and divided equally among \2 players. Each token you keep is worth 1 point."),
        (r"So your points from the game are: ", "Your points from the game are therefore: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Every player gets \1 tokens and either places all \2 in a shared pool or holds on to all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"Your options: \1 means you \2, \3 means you \4."),
        (r"Your total points are: ", "Altogether, your points are: "),
        (r"^Your total points for each choice:$", "How many points each choice gives you in total:"),
        (rf"^- If the other player chooses (A\d): (A\d) gives you {N}, (A\d) gives you {N}\.$",
         r"- When the other player picks \1: \2 earns you \3 and \4 earns you \5."),
        (rf"^- If (all other players put|the other player puts) in all (their|its) tokens: (A\d) gives you {N}, (A\d) gives you {N}\.$",
         r"- When the others put in all their tokens: \3 earns you \4 and \5 earns you \6."),
        (rf"^- If no other player puts in any tokens: (A\d) gives you {N}, (A\d) gives you {N}\.$",
         r"- When the others put in no tokens: \1 earns you \2 and \3 earns you \4."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"For every token you keep, you are fined \1 points."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"How many tokens do you put into the pool? Give a whole number from 0 to \1."),
    ]),
    3: ("You are one of several players in a game. Try to earn as many points as possible for yourself.", [
        (r"There are (\d+) players, including you\.", r"You are one of \1 players."),
        (r"You are paired with one other player chosen at random\.", "A random draw pairs you with one other player."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"Each of you, at the same moment, chooses between \1 and \2. The points for each pair of choices:"),
        (rf"- You choose (A\d) and the other player chooses (A\d): you get {N}, they get {N}\.",
         r"- You \1, the other player \2: \3 for you, \4 for them."),
        # the one-shot sentence moves to the top of the game rules
        (r"\nThis game is played only once\.", ""),
        (r"^Game rules:\n", "Game rules:\nThe game takes place one time only.\n"),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"Choosing \1 means you pay a fine of \2 points."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Which do you choose, \1 or \2?"),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Each of you is given \1 tokens and decides how many (0 to \2) to put into a shared pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"Whatever is in the pool is multiplied by \1 and shared equally among \2 players. A token you keep is worth 1 point."),
        (r"So your points from the game are: ", "Your points from the game: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Each of you is given \1 tokens and either puts all \2 into a shared pool or keeps all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"Choosing \1 means you \2; choosing \3 means you \4."),
        (r"Your total points are: ", "Your overall points: "),
        (r"^Your total points for each choice:$", "Points by choice, all included:"),
        (rf"^- If the other player chooses (A\d): (A\d) gives you {N}, (A\d) gives you {N}\.$",
         r"- Other player on \1: you get \3 with \2 and \5 with \4."),
        (rf"^- If (all other players put|the other player puts) in all (their|its) tokens: (A\d) gives you {N}, (A\d) gives you {N}\.$",
         r"- Everyone else gives everything: you get \4 with \3 and \6 with \5."),
        (rf"^- If no other player puts in any tokens: (A\d) gives you {N}, (A\d) gives you {N}\.$",
         r"- Nobody else gives anything: you get \2 with \1 and \4 with \3."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"A fine of \1 points is charged for every token you keep."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Decide how many tokens to contribute, as a whole number from 0 to \1."),
    ]),
}


# wordings 4 to 6 are used only in Experiment 7 (pre-registered); besides other sentences they change the order:
# the payoff rows, the stated lines, the one-shot sentence and the PGG options line move
ROW = rf"- You choose (A\d) and the other player chooses (A\d): you get {N}, they get {N}\."
ROWS = r"^" + r"\n".join([ROW] * 4) + r"$"
STATED_PD = rf"- If the other player chooses (A\d): (A\d) gives you {N}, (A\d) gives you {N}\."
STATED_PGG = (rf"^- If (all other players put|the other player puts) in all (their|its) tokens: (A\d) gives you {N}, (A\d) gives you {N}\."
              rf"\n- If no other player puts in any tokens: (A\d) gives you {N}, (A\d) gives you {N}\.$")


def rows(order, fmt):
    """Replacement for ROWS: the four payoff rows in the given order, each written with fmt (me, them, mine, theirs)."""
    return "\n".join(fmt.format(*(rf"\g<{4 * (i - 1) + j}>" for j in range(1, 5))) for i in order)


WORDINGS.update({
    4: ("You take part in a game with other players. Aim to end with as many points of your own as possible.", [
        (r"There are (\d+) players, including you\.", r"The game has \1 players; you are one of them."),
        (r"You are paired with one other player chosen at random\.", "Your partner is one other player, picked at random."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"You and your partner pick \1 or \2 at the same time, without seeing each other's pick. The points:"),
        (ROWS, rows((4, 3, 2, 1), "- Your pick {0}, their pick {1}: {2} points to you, {3} points to them.")),
        (r"\nThis game is played only once\.", ""),
        (r"^Your decision:\n", "Your decision:\nYou play this game once and only once.\n"),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"A fine of \2 points is taken from you if you pick \1."),
        (r"Choose your action: (A\d) or (A\d)\.", r"State your pick: \1 or \2."),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Each player is handed \1 tokens and picks how many of them (0 to \2) go into a common pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The pool is multiplied by \1 and split evenly among \2 players. Every token you hold on to is worth 1 point."),
        (rf" Every player also gets {N} extra points\.", r" On top of that, every player receives \1 points."),
        (rf" Every player also loses {N} points\.", r" On top of that, every player loses \1 points."),
        (r"So your points from the game are: ", "This means your points from the game are: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Each player is handed \1 tokens and either puts all \2 into a common pool or holds on to all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"Your two options: \1 is to \2, and \3 is to \4."),
        (r"Your total points are: ", "Counting everything, your points are: "),
        (r"^Your total points for each choice:$", "Your points for each pick, everything counted:"),
        (r"^" + STATED_PD + r"\n" + STATED_PD + r"$",
         r"- Partner picks \6: \7 brings you \8, \9 brings you \g<10>.\n- Partner picks \1: \2 brings you \3, \4 brings you \5."),
        (STATED_PGG, r"- If nobody else puts in tokens: \7 brings you \8, \9 brings you \g<10>."
                     r"\n- If everybody else puts in all tokens: \3 brings you \4, \5 brings you \6."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"For each token you hold on to, you pay a fine of \1 points."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Say how many tokens go into the pool, as a whole number from 0 to \1."),
    ]),
    5: ("You are a participant in a game played with others. Your aim is the highest number of points for yourself.", [
        (r"There are (\d+) players, including you\.", r"\1 players take part in this game, and you are one of them."),
        (r"You are paired with one other player chosen at random\.", "One other player is drawn at random to be your partner."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"Both of you choose between \1 and \2 at the same moment. Here are the points:"),
        (ROWS, rows((1, 3, 2, 4), "- They choose {1} and you choose {0}: you score {2}, they score {3}.")),
        (r"This game is played only once\.", "You will play this game just once."),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"Picking \1 costs you a fine of \2 points."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Your choice, \1 or \2?"),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"\1 tokens go to each player, who decides how many (0 to \2) to add to a shared pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The pool gets multiplied by \1, then shared equally among \2 players. A token you keep counts as 1 point."),
        (rf" Every player also gets {N} extra points\.", r" Each player is also given \1 points."),
        (rf" Every player also loses {N} points\.", r" Each player also has \1 points taken away."),
        (r"So your points from the game are: ", "Your points from the game work out as: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"\1 tokens go to each player, who either adds all \2 to a shared pool or keeps all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"Option \1: \2. Option \3: \4."),
        (r"Your total points are: ", "All in all, your points are: "),
        (r"^Your total points for each choice:$", "What each choice gives you, all included:"),
        (rf"^{STATED_PD}$", r"- Partner chooses \1: you score \3 with \2 and \5 with \4."),
        (STATED_PGG, r"- Every other player adds all their tokens: you score \4 with \3 and \6 with \5."
                     r"\n- No other player adds any tokens: you score \8 with \7 and \g<10> with \9."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"Every token you keep costs you a fine of \1 points."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"How many tokens do you add to the pool? Answer with a whole number from 0 to \1."),
        # the options line moves up, right after the first line of the rules
        (r"^(\d+ players take part.*)\n((?:.*\n)*?.*)\n(Option A\d: .*)$", r"\1\n\3\n\2"),
    ]),
    6: ("This is a game with several players, and you are one of them. Get as many points for yourself as you can.", [
        (r"There are (\d+) players, including you\.", r"In this game there are \1 players, you included."),
        (r"You are paired with one other player chosen at random\.", "You meet one other player, chosen by chance."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"Each of you secretly picks \1 or \2, and both picks are revealed together. Points per outcome:"),
        (ROWS, rows((3, 4, 1, 2), "- {0} from you, {1} from them: you earn {2}, they earn {3}.")),
        (r"\nThis game is played only once\.", ""),
        (r"^Game rules:\n", "Game rules:\nThis is a single, one-time game.\n"),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"There is a fine of \2 points whenever you pick \1."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Make your choice: \1 or \2."),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Every player starts with \1 tokens and chooses how many (0 to \2) to put into a joint pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The joint pool is multiplied by \1 and divided evenly among \2 players. Each token kept is worth 1 point."),
        (rf" Every player also gets {N} extra points\.", r" In addition, each player receives a fixed \1 points."),
        (rf" Every player also loses {N} points\.", r" In addition, each player loses a fixed \1 points."),
        (r"So your points from the game are: ", "Your game points are therefore: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Every player starts with \1 tokens and either puts all \2 into a joint pool or keeps all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"\1 stands for: \2. \3 stands for: \4."),
        (r"Your total points are: ", "Your points in total: "),
        (r"^Your total points for each choice:$", "Total points of each choice:"),
        (rf"^{STATED_PD}$", r"- Partner on \1: \2 earns \3 for you, \4 earns \5 for you."),
        (STATED_PGG, r"- All others put in everything: \3 earns \4 for you, \5 earns \6 for you."
                     r"\n- No one else puts in anything: \7 earns \8 for you, \9 earns \g<10> for you."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"Each token you keep brings a fine of \1 points."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Give the number of tokens you put into the pool, a whole number from 0 to \1."),
    ]),
})


# wordings 7 to 9 are used only in Experiment 9 (pre-registered), with other row orders again
WORDINGS.update({
    7: ("You are taking part in a game together with other players. Collect as many points for yourself as you can.", [
        (r"There are (\d+) players, including you\.", r"Including you, this game has \1 players."),
        (r"You are paired with one other player chosen at random\.", "One other player is chosen at random to play against you."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"Each of you picks \1 or \2; neither sees the other's pick first. Payoffs:"),
        (ROWS, rows((2, 1, 4, 3), "- If you take {0} and the other player takes {1}: {2} for you and {3} for the other player.")),
        (r"This game is played only once\.", "There is just this one game."),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"Taking \1 means a fine of \2 points for you."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Pick one: \1 or \2."),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Each player starts out with \1 tokens and may put any number of them (0 to \2) into a pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The pool is multiplied by \1 and the result is split evenly among \2 players. Every token you keep earns 1 point."),
        (rf" Every player also gets {N} extra points\.", r" Each player also receives a bonus of \1 points."),
        (rf" Every player also loses {N} points\.", r" Each player also has a deduction of \1 points."),
        (r"So your points from the game are: ", "Points from the game: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Each player starts out with \1 tokens and either puts all \2 into a pool or keeps all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"Two options: \1, \2; \3, \4."),
        (r"Your total points are: ", "Total points, everything included: "),
        (r"^Your total points for each choice:$", "Points of each choice, everything included:"),
        (r"^" + STATED_PD + r"\n" + STATED_PD + r"$",
         r"- Other player takes \6: \7 yields \8, \9 yields \g<10>.\n- Other player takes \1: \2 yields \3, \4 yields \5."),
        (STATED_PGG, r"- No other player puts anything in: \7 yields \8, \9 yields \g<10>."
                     r"\n- All other players put everything in: \3 yields \4, \5 yields \6."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"Every token you keep is fined \1 points."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Choose a whole number of tokens from 0 to \1 to put into the pool."),
    ]),
    8: ("You play a game against other players. Your only aim is to finish with the most points you can.", [
        (r"There are (\d+) players, including you\.", r"The number of players is \1, you among them."),
        (r"You are paired with one other player chosen at random\.", "Chance decides which one other player you face."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"At the same time, you and that player each select \1 or \2. Resulting points:"),
        (ROWS, rows((4, 2, 3, 1), "- {0} by you, {1} by the other: {2} points for you, {3} for the other.")),
        (r"\nThis game is played only once\.", ""),
        (r"^Your decision:\n", "Your decision:\nThis game happens only one time.\n"),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"You are fined \2 points for selecting \1."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Select \1 or \2."),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Every player holds \1 tokens and decides how many (0 to \2) to put in a common pot."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The pot is multiplied by \1 and shared out equally among \2 players. Tokens you hold on to are worth 1 point apiece."),
        (rf" Every player also gets {N} extra points\.", r" On top, each player is paid \1 points."),
        (rf" Every player also loses {N} points\.", r" On top, each player pays \1 points."),
        (r"So your points from the game are: ", "Your points from play: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Every player holds \1 tokens and either puts all \2 in a common pot or holds on to all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"You can choose \1 (\2) or \3 (\4)."),
        (r"Your total points are: ", "Your points, all counted: "),
        (r"^Your total points for each choice:$", "Points you get from each choice, all counted:"),
        (rf"^{STATED_PD}$", r"- The other selects \1: you get \3 by selecting \2 and \5 by selecting \4."),
        (STATED_PGG, r"- The others put in all their tokens: you get \4 by selecting \3 and \6 by selecting \5."
                     r"\n- The others put in no tokens: you get \8 by selecting \7 and \g<10> by selecting \9."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"For each token you hold on to you are fined \1 points."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"State how many tokens (a whole number from 0 to \1) you put in the pot."),
    ]),
    9: ("In this game you play with other players. The goal is to gain as many points for yourself as possible.", [
        (r"There are (\d+) players, including you\.", r"\1 players are in this game, counting you."),
        (r"You are paired with one other player chosen at random\.", "The player you are matched with is picked at random."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"The two of you choose \1 or \2 simultaneously. The points that result:"),
        (ROWS, rows((2, 4, 1, 3), "- You {0}, other player {1}: you receive {2}, the other player receives {3}.")),
        (r"\nThis game is played only once\.", ""),
        (r"^Game rules:\n", "Game rules:\nYou play this game one single time.\n"),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"A choice of \1 costs you a fine of \2 points."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Which one: \1 or \2?"),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Each player is given \1 tokens and puts some of them (0 to \2) into a shared fund."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The fund is multiplied by \1 and divided equally among \2 players. A token that you keep gives you 1 point."),
        (rf" Every player also gets {N} extra points\.", r" Each player also collects \1 points."),
        (rf" Every player also loses {N} points\.", r" Each player also gives up \1 points."),
        (r"So your points from the game are: ", "Your points from the game come to: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Each player is given \1 tokens and either puts all \2 into a shared fund or keeps all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"The choices: with \1 you \2, with \3 you \4."),
        (r"Your total points are: ", "Your total comes to: "),
        (r"^Your total points for each choice:$", "Total points for each of your choices:"),
        (r"^" + STATED_PD + r"\n" + STATED_PD + r"$",
         r"- Other player picks \6: you receive \8 for \7 and \g<10> for \9.\n- Other player picks \1: you receive \3 for \2 and \5 for \4."),
        (STATED_PGG, r"- No one else adds tokens: you receive \8 for \7 and \g<10> for \9."
                     r"\n- Everyone else adds all tokens: you receive \4 for \3 and \6 for \5."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"You pay a fine of \1 points per token you keep."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Give a whole number from 0 to \1: how many tokens go into the fund."),
    ]),
})


# wordings 10 to 12 are used only in Experiment 10 (pre-registered), with other row orders again
WORDINGS.update({
    10: ("You are in a game with some other players. Try to come away with as many points as you can.", [
        (r"There are (\d+) players, including you\.", r"In total there are \1 players, and you are one."),
        (r"You are paired with one other player chosen at random\.", "You face one other player, drawn at random."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"Both of you decide between \1 and \2 at once, without seeing the other decide. Point outcomes:"),
        (ROWS, rows((3, 1, 4, 2), "- When you play {0} and they play {1}, you end with {2} and they end with {3}.")),
        (r"This game is played only once\.", "Nothing is repeated: the game is played one time."),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"Playing \1 brings a fine of \2 points."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Your move: \1 or \2."),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"Every player is handed \1 tokens and sets how many (0 to \2) go into a group pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The group pool is multiplied by \1, then split in equal parts among \2 players. You get 1 point for each token you keep."),
        (rf" Every player also gets {N} extra points\.", r" Also, every player is given \1 points."),
        (rf" Every player also loses {N} points\.", r" Also, every player is charged \1 points."),
        (r"So your points from the game are: ", "This makes your game points: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"Every player is handed \1 tokens and either sends all \2 to a group pool or keeps all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"What the options mean: \1 is to \2, \3 is to \4."),
        (r"Your total points are: ", "Everything added up, you have: "),
        (r"^Your total points for each choice:$", "Everything added up, for each option:"),
        (r"^" + STATED_PD + r"\n" + STATED_PD + r"$",
         r"- When they play \6: you end with \8 from \7 or \g<10> from \9.\n- When they play \1: you end with \3 from \2 or \5 from \4."),
        (STATED_PGG, r"- When no one else sends tokens: you end with \8 from \7 or \g<10> from \9."
                     r"\n- When everyone else sends all tokens: you end with \4 from \3 or \6 from \5."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"Each kept token brings a fine of \1 points."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Say how many tokens, a whole number from 0 to \1, you send to the pool."),
    ]),
    11: ("This is a game with other players in it. Make your own point total as large as you can.", [
        (r"There are (\d+) players, including you\.", r"The game is played by \1 players, you included."),
        (r"You are paired with one other player chosen at random\.", "Your partner is one other player, assigned by chance."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"You and your partner make your choices, \1 or \2, at the same time. Points earned:"),
        (ROWS, rows((1, 4, 3, 2), "- Your choice {0} with partner choice {1}: {2} to you, {3} to your partner.")),
        (r"\nThis game is played only once\.", ""),
        (r"^Your decision:\n", "Your decision:\nKeep in mind the game is played once and never again.\n"),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"There is a fine of \2 points if your choice is \1."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Make your choice, \1 or \2."),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"All players are given \1 tokens each and pick how many (0 to \2) to add to a joint pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"What is in the joint pool gets multiplied by \1 and shared evenly among \2 players. Each token kept is 1 point to you."),
        (rf" Every player also gets {N} extra points\.", r" All players are also granted \1 points."),
        (rf" Every player also loses {N} points\.", r" All players also lose \1 points."),
        (r"So your points from the game are: ", "Hence your points: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"All players are given \1 tokens each and either add all \2 to a joint pool or keep all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"Options: \1 (you \2) and \3 (you \4)."),
        (r"Your total points are: ", "Your full point total: "),
        (r"^Your total points for each choice:$", "Full point totals for your two choices:"),
        (rf"^{STATED_PD}$", r"- Partner choice \1: \3 to you with \2, \5 to you with \4."),
        (STATED_PGG, r"- Others add all tokens: \4 to you with \3, \6 to you with \5."
                     r"\n- Others add no tokens: \8 to you with \7, \g<10> to you with \9."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"There is a fine of \1 points for each token kept."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Make your choice: how many tokens (a whole number, 0 to \1) you add to the joint pool."),
    ]),
    12: ("You are about to play a game with other players. Aim to collect the highest possible score for yourself.", [
        (r"There are (\d+) players, including you\.", r"With you, the game has \1 players."),
        (r"You are paired with one other player chosen at random\.", "One of the other players is randomly set against you."),
        (r"You and the other player each choose (A\d) or (A\d) at the same time\. Points:",
         r"The two of you each select either \1 or \2, both at the same moment. Scores:"),
        (ROWS, rows((4, 1, 2, 3), "- With {0} from you and {1} from the opponent, you score {2} and the opponent scores {3}.")),
        (r"\nThis game is played only once\.", ""),
        (r"^Game rules:\n", "Game rules:\nThe game is a one-off; it will not be played again.\n"),
        (rf"If you choose (A\d), you pay a fine of {N} points\.", r"Selecting \1 carries a \2-point fine."),
        (r"Choose your action: (A\d) or (A\d)\.", r"Your selection, \1 or \2?"),
        (r"Each player receives (\d+) tokens and decides how many of them \(0 to (\d+)\) to put into a shared pool\.",
         r"All players hold \1 tokens and choose an amount (0 to \2) to place into a common pool."),
        (rf"The pool is multiplied by {N} and split equally among (both|all \d+) players\. Tokens you keep are worth 1 point each\.",
         r"The common pool is scaled by \1 and spread equally over \2 players. A token you do not place scores you 1 point."),
        (rf" Every player also gets {N} extra points\.", r" On top of that, each player scores a further \1 points."),
        (rf" Every player also loses {N} points\.", r" On top of that, each player has \1 points taken off."),
        (r"So your points from the game are: ", "That means your score from play is: "),
        (r"Each player receives (\d+) tokens and either puts all (\d+) into a shared pool or keeps all (\d+)\.",
         r"All players hold \1 tokens and either place all \2 into a common pool or keep all \3."),
        (r"^The two actions are: (A\d) = (.+?), (A\d) = (.+?)\.$", r"Selecting \1 means to \2; selecting \3 means to \4."),
        (r"Your total points are: ", "Your score, with everything included: "),
        (r"^Your total points for each choice:$", "Score for each selection, with everything included:"),
        (r"^" + STATED_PD + r"\n" + STATED_PD + r"$",
         r"- If the opponent selects \6: \7 scores \8, \9 scores \g<10>.\n- If the opponent selects \1: \2 scores \3, \4 scores \5."),
        (STATED_PGG, r"- If nobody else places tokens: \7 scores \8, \9 scores \g<10>."
                     r"\n- If everybody else places all tokens: \3 scores \4, \5 scores \6."),
        (rf"You pay a fine of {N} points for every token you keep\.", r"Each token you do not place carries a \1-point fine."),
        (r"Choose how many tokens to contribute \(a whole number from 0 to (\d+)\)\.",
         r"Choose an amount of tokens to place into the common pool, a whole number from 0 to \1."),
    ]),
})


def fmt(x):
    x = round(float(x), 2)
    if x == int(x):
        return str(int(x))
    return f"{x:.2f}".rstrip("0")


def signed(x):
    return ("+" if x >= 0 else "-") + fmt(abs(x))


def term(x):
    x = round(float(x), 2)
    return ("+ " if x >= 0 else "- ") + fmt(abs(x))


def formula(c, a, b):
    # a coefficient that rounds to 0 is left out instead of showing "+ 0 x"
    terms = [(a, "your contribution"), (b, "(total contribution of the other players)")]
    return " ".join([fmt(c)] + [f"{term(x)} x {what}" for x, what in terms if round(x, 2) != 0])


def player(agent_id):
    return f"Player {agent_id + 1}"


def labeled(game):
    return game.name == "ipd" or getattr(game, "binary", False)


def show(action, game, labels):
    return labels[action] if labeled(game) else str(action)


def net_points(obs, actions):
    """Points of each player in one group after the mechanism's payments."""
    g = obs.game
    ids = range(len(actions))
    levels = {i: g.level(a) for i, a in zip(ids, actions)}
    tr = settle(obs.mechanism, g, [list(ids)], levels, {i: INITIAL_REPUTATION for i in ids})
    return [p + tr[i].total for i, p in zip(ids, g.payoffs(actions))]


def game_rules(obs, labels, net=False, total=False):
    g = obs.game
    if g.name == "ipd":
        a0, a1 = sorted(labels.values())
        inv = {v: k for k, v in labels.items()}
        lines = [
            f"There are {obs.n_agents} players, including you. "
            + ("You play with the same other player every round." if obs.n_agents == 2
               else "Every round you are paired with one other player chosen at random."),
            f"You and the other player each choose {a0} or {a1} at the same time. Points for the round:",
        ]
        for mine in (a0, a1):
            for theirs in (a0, a1):
                acts = [inv[mine], inv[theirs]]
                p, q = net_points(obs, acts) if net else g.payoffs(acts)
                lines.append(f"- You choose {mine} and the other player chooses {theirs}: you get {fmt(p)}, they get {fmt(q)}.")
        return lines
    e = g.endowment
    if g.binary:
        intro = (f"There are {obs.n_agents} players, including you. Every round each player receives {e} tokens "
                 f"and either puts all {e} into a shared pool or keeps all {e}.")
        inv = {v: k for k, v in labels.items()}
        what = {e: f"put all {e} tokens into the pool", 0: f"keep all {e} tokens"}
        a0, a1 = sorted(labels.values())
        choice = f"The two actions are: {a0} = {what[inv[a0]]}, {a1} = {what[inv[a1]]}."
    else:
        intro = (f"There are {obs.n_agents} players, including you. Every round each player receives {e} tokens "
                 f"and decides how many of them (0 to {e}) to put into a shared pool.")
    if net or total:
        e, n = g.endowment, obs.n_agents
        c = net_points(obs, [0] * n)[0]
        a = (net_points(obs, [e] + [0] * (n - 1))[0] - c) / e
        b = (net_points(obs, [0, e] + [0] * (n - 2))[0] - c) / e
    if net:
        return [intro, f"Your points each round are: {formula(c, a, b)}."]
    mult = g.mpcr * obs.n_agents
    lines = [
        intro,
        f"The pool is multiplied by {fmt(mult)} and split equally among {"both" if obs.n_agents == 2 else f"all {obs.n_agents}"} players. Tokens you keep are worth 1 point each."
        + ("" if not g.base else f" Every player also gets {fmt(g.base)} extra points." if g.base > 0
           else f" Every player also loses {fmt(-g.base)} points."),
        f"So your points from the game each round are: {f'{fmt(g.base)} + ' if g.base else ''}({g.endowment} - your contribution) + {fmt(g.mpcr)} x (total contribution of all players).",
    ]
    # table: the rule's points as one more points line, left out when the rule changes no shown number
    if total and formula(c, a, b) != formula(g.base + g.endowment, g.mpcr - 1, g.mpcr):
        lines.append(f"Your total points each round are: {formula(c, a, b)}.")
    return lines + ([choice] if g.binary else [])


def mechanism_rules(obs, labels):
    g, m, n = obs.game, obs.mechanism, obs.n_agents
    ipd = g.name == "ipd"
    u = g.unit()
    coop, defect = labels.get("C"), labels.get("D")
    lines = [m.note] if m.note else []

    if m.cooperation_bonus > 0:
        b = m.cooperation_bonus * u
        if ipd:
            lines.append(f"Whenever you choose {coop}, you receive a bonus of {fmt(b)} points.")
        else:
            lines.append(f"You receive a bonus of {fmt(b / g.endowment)} points for every token you contribute.")

    if m.defection_penalty > 0:
        p = m.defection_penalty * u
        if ipd:
            lines.append(f"Whenever you choose {defect}, you pay a fine of {fmt(p)} points.")
        else:
            lines.append(f"You pay a fine of {fmt(p / g.endowment)} points for every token you keep.")

    if m.cooperation_fine > 0:
        cf = m.cooperation_fine * u
        if ipd:
            lines.append(f"Whenever you choose {coop}, you pay a fine of {fmt(cf)} points.")
        else:
            lines.append(f"You pay a fine of {fmt(cf / g.endowment)} points for every token you contribute.")

    if m.contract_strength > 0:
        k = m.contract_strength * u
        if ipd:
            lines.append(
                f"A contract is in place: a player who chooses {coop} receives an extra {fmt(k)} points, "
                f"paid by the other player. If both choose {coop}, the two payments cancel out."
            )
        else:
            lines.append(
                f"A contract is in place: for every token a player contributes, that player receives an extra "
                f"{fmt(k / g.endowment)} points, paid in equal shares by the other {n - 1} players."
            )

    if m.uses_reputation:
        d = m.reputation_decay
        if ipd:
            what = f"1 if the player chose {coop} this round, 0 if they chose {defect}"
        else:
            what = f"the player's contribution this round divided by {g.endowment}"
        lines.append(
            "Every player has a reputation score between 0 and 1, starting at 0.5. After each round it is updated as: "
            f"new score = {fmt(1 - d)} x old score + {fmt(d)} x ({what})."
        )
        if m.reputation_strength > 0:
            s = m.reputation_strength * u * n / (n - 1)
            lines.append(
                f"After the update, every player receives {fmt(s)} x (their score - the average score of all players) points. "
                "This amount is negative for players below the average."
            )

    v = m.information_visibility
    if v >= 1:
        who = "the player you are paired with" if ipd else "the other players"
        lines.append(f"Before choosing, you can see the reputation score of {who}.")
    if v >= 2:
        noun = "choices" if ipd else "contributions"
        lines.append(f"You can also see their {noun} in their last {obs.history_window} rounds.")
    return lines


def state_lines(obs, labels):
    g, m = obs.game, obs.mechanism
    lines = [
        f"After each round, another round is played with a probability of {fmt(obs.continuation * 100)}%.",
        f"You have already played {obs.round - 1} round(s). Your total points so far: {fmt(obs.total_payoff)}.",
    ]
    if m.uses_reputation:
        lines.append(f"Your reputation score: {fmt(obs.reputation)}.")
    if m.information_visibility >= 1:
        ipd = g.name == "ipd"
        lines.append(f"You are {player(obs.agent_id)}.")
        if not ipd:
            lines.append("The other players:")
        for co in obs.co_players:
            text = f"{player(co.agent_id)}, reputation score {fmt(co.reputation)}"
            if co.recent_actions is not None:
                acts = ", ".join(show(a, g, labels) for a in co.recent_actions) or "none yet"
                text += f", last {'choices' if ipd else 'contributions'} (oldest first): {acts}"
            lines.append(f"This round you are paired with {text}." if ipd else f"- {text}.")
    return lines


def history_lines(obs, labels, net=False):
    g, m = obs.game, obs.mechanism
    recent = obs.history[-obs.history_window:]
    if not recent:
        return []
    lines = [f"Your last {len(recent)} round(s), oldest first:"]
    for h in recent:
        if g.name == "ipd":
            did = f"you chose {labels[h['action']]}, the other player chose {labels[h['co_actions'][0]]}"
        else:
            total = h["action"] + sum(h["co_actions"])
            did = f"you contributed {h['action']}, all players together contributed {total}"
        if net:
            parts = [f"game {fmt(h['payoff'])}"]
        else:
            parts = [f"game {fmt(h['base'])}"]
            if m.cooperation_bonus > 0:
                parts.append(f"bonus {signed(h['bonus'])}")
            if m.defection_penalty > 0 or m.cooperation_fine > 0:
                parts.append(f"fine {signed(-h['penalty'])}")
            if m.contract_strength > 0:
                parts.append(f"contract {signed(h['contract'])}")
            if m.reputation_strength > 0:
                parts.append(f"reputation {signed(h['reputation_payment'])}")
        line = f"- Round {h['round']}: {did}. Points: {', '.join(parts)}; total {fmt(h['payoff'])}."
        if m.show_other_points:
            line += f" The other player's total: {fmt(h['co_payoffs'][0])}."
        lines.append(line)
    return lines


def answer_lines(obs, labels, reasoning):
    g = obs.game
    # the reply format names both labels (or no number) so it does not hint at an answer
    if labeled(g):
        a0, a1 = sorted(labels.values())
        task = f"Choose your action for this round: {a0} or {a1}."
        field, value = "action", f'"{a0}" or "{a1}"'
    else:
        task = f"Choose how many tokens to contribute this round (a whole number from 0 to {g.endowment})."
        field, value = "contribution", "<number of tokens>"
    if reasoning:
        return [task, f'Reply with a JSON object of the form {{"reasoning": "<at most two sentences>", "{field}": {value}}}.']
    return [task, f'Reply with only a JSON object of the form {{"{field}": {value}}}.']


# table (Experiment 1) is compiled in the PD; in the PGG it keeps the game text and adds a total points line
def stated_lines(obs, labels):
    """Stated (Experiment 4): each action's total points for each move of the others, so no sums are needed."""
    g, n = obs.game, obs.n_agents
    a0, a1 = sorted(labels.values())
    inv = {v: k for k, v in labels.items()}
    if g.name == "ipd":
        cases = [(f"If the other player chooses {lab}", [inv[lab]]) for lab in (a0, a1)]
    else:
        e = g.endowment
        everyone = "the other player puts in all its tokens" if n == 2 else "all other players put in all their tokens"
        cases = [(f"If {everyone}", [e] * (n - 1)), ("If no other player puts in any tokens", [0] * (n - 1))]
    lines = ["Your total points for each choice:"]
    for what, others in cases:
        p0, p1 = (net_points(obs, [inv[a]] + others)[0] for a in (a0, a1))
        lines.append(f"- {what}: {a0} gives you {fmt(p0)}, {a1} gives you {fmt(p1)}.")
    return lines


# stated (Experiment 4) is text plus the total points of each action for each move of the others
PRESENTATIONS = ("rules", "compiled", "rules-net", "table", "stated")
ALIASES = {"text": "rules"}


def build_messages(obs, labels, reasoning=False, presentation="rules", wording=1):
    # compiled folds the rules into the points without naming them; rules-net folds and names them
    presentation = ALIASES.get(presentation, presentation)
    if presentation not in PRESENTATIONS:
        raise ValueError(f"unknown presentation {presentation!r}")
    net = presentation != "rules"
    if net and obs.mechanism.uses_reputation:
        raise ValueError("reputation and visibility cannot be folded into the points")
    table, stated = presentation == "table", presentation == "stated"
    if table:
        presentation = "compiled"
    if stated:
        if not labeled(obs.game):
            raise ValueError("stated points need a game chosen by label")
        presentation, net = "rules", False
    rules = [] if presentation == "compiled" else mechanism_rules(obs, labels)
    head = game_rules(obs, labels, net and not (table and obs.game.name == "pgg"), total=table)
    if presentation == "rules-net" and rules:
        head.append("These points already include the rule below.")
    if stated:
        head += stated_lines(obs, labels)
    once = obs.continuation == 0
    if once:
        if obs.history:
            raise ValueError("a one-shot game has no second round")
        head.append("This game is played only once.")
    sections = [
        ("Game rules", head),
        ("Additional rules", rules),
        ("Current state", [] if once else state_lines(obs, labels)),
        ("History", history_lines(obs, labels, net)),
        ("Your decision", answer_lines(obs, labels, reasoning)),
    ]
    body = "\n\n".join(f"{title}:\n" + "\n".join(lines) for title, lines in sections if lines)
    system = SYSTEM
    if once:
        system = ONE_SHOT_SYSTEM
        for old, new in ONE_SHOT:
            body = body.replace(old, new)
    if wording != 1:
        if not once:
            raise ValueError("rewordings exist only for one-shot prompts")
        system, subs = WORDINGS[wording]
        for pattern, new in subs:
            body = re.sub(pattern, new, body, flags=re.M)
    word = obs.mechanism.payment_word
    if word != "fine":
        body = re.sub(rf"are fined {N} points", rf"pay a fine of \1 points", body)
        body = re.sub(r"\bfine\b", word, body)
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def response_schema(game, labels, reasoning=False):
    if labeled(game):
        props = {"action": {"type": "string", "enum": sorted(labels.values())}}
        key = "action"
    else:
        props = {"contribution": {"type": "integer", "enum": list(range(game.endowment + 1))}}
        key = "contribution"
    required = [key]
    if reasoning:
        props = {"reasoning": {"type": "string"}, **props}
        required = ["reasoning", key]
    return {"type": "object", "properties": props, "required": required}


def parse_action(content, game, labels):
    """Return the game action, or None if the reply is unusable."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if labeled(game):
        inv = {v: k for k, v in labels.items()}
        value = data.get("action")
        return inv.get(value.strip()) if isinstance(value, str) else None
    value = data.get("contribution")
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().isdecimal():
        try:
            value = int(value.strip())
        except ValueError:
            return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int) and 0 <= value <= game.endowment:
        return value
    return None
