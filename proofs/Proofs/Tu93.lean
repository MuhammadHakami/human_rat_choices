/-
  Vision4Neuro (2026-12-24): the fly's walk through level 1 of TU93, a real ARC-AGI-3 game whose task is to walk a maze from its start to its exit.
  The maze is copied from the game's own file (environment_files/tu93, MIT, ARC Prize Foundation) by arc_fly/tu93.py: 6 x 6 places the player can stand on, and which neighbours are joined.
  The walk is the scored run of the registered study (data/audit/fly_arc_tu93_strict_20261224, fear off, seed 0): the body ends on the exit tile and no move was added. One entry for each move. The official engine accepts it too.
  1. fly_solves_level_1: every move follows an open corridor, the walk starts at the start and ends on the exit, in 18 moves, inside the game's allowance of 50.
  2. no_shorter_walk: no walk whatever reaches the exit in fewer than 18 moves, so the fly's walk is a shortest one.
  Core Lean only; the finite checks run in the kernel (`decide`).
-/
namespace TU93

abbrev Place := Fin 6 × Fin 6                                   -- row, column

def right : List (List Nat) := [[1, 0, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0], [0, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 0], [1, 1, 1, 0, 1, 0], [1, 0, 0, 1, 0, 0]]      -- 1: joined to the place on its right
def down : List (List Nat) := [[0, 1, 1, 0, 1, 0], [0, 1, 1, 1, 0, 1], [0, 0, 0, 1, 0, 1], [1, 1, 0, 0, 0, 0], [0, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]]       -- 1: joined to the place below
def toExit : List (List Nat) := [[18, 17, 14, 15, 14, 99], [99, 16, 13, 12, 13, 14], [99, 15, 14, 11, 99, 15], [9, 8, 9, 10, 17, 16], [8, 7, 6, 5, 2, 1], [9, 8, 99, 4, 3, 0]]   -- moves to the exit

def at' (m : List (List Nat)) (p : Place) : Nat := (m.getD p.1.val []).getD p.2.val 0

/-- One legal move: to a joined neighbour. -/
def move (a b : Place) : Bool :=
  (a.1.val == b.1.val && a.2.val + 1 == b.2.val && at' right a == 1) || (a.1.val == b.1.val && b.2.val + 1 == a.2.val && at' right b == 1) ||
  (a.2.val == b.2.val && a.1.val + 1 == b.1.val && at' down a == 1) || (a.2.val == b.2.val && b.1.val + 1 == a.1.val && at' down b == 1)

def start : Place := (0, 0)
def exit' : Place := (5, 5)

/-- The moves w, taken one after the other from a, are all legal and end on the exit. -/
def solves (a : Place) : List Place → Bool
  | [] => a == exit'
  | b :: w => move a b && solves b w

def flyWalk : List Place := [(0, 1), (1, 1), (2, 1), (2, 2), (1, 2), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1), (4, 1), (4, 2), (4, 3), (5, 3), (5, 4), (4, 4), (4, 5), (5, 5)]

theorem fly_solves_level_1 : solves start flyWalk = true ∧ flyWalk.length = 18 ∧ flyWalk.length ≤ 50 := by decide

theorem one_move_one_closer' : ∀ r c r' c' : Fin 6, move (r, c) (r', c') = true → at' toExit (r, c) ≤ at' toExit (r', c') + 1 := by
  set_option maxRecDepth 100000 in decide

theorem one_move_one_closer (a b : Place) (h : move a b = true) : at' toExit a ≤ at' toExit b + 1 :=
  one_move_one_closer' a.1 a.2 b.1 b.2 h

theorem moves_needed (w : List Place) : ∀ a, solves a w = true → at' toExit a ≤ w.length := by
  induction w with
  | nil => intro a h; have : a = exit' := by simpa [solves] using h
           subst this; decide
  | cons b w ih =>
    intro a h
    rw [solves, Bool.and_eq_true] at h
    have h1 := one_move_one_closer a b h.1
    have h2 := ih b h.2
    simp only [List.length_cons]; omega

theorem no_shorter_walk (w : List Place) (h : solves start w = true) : 18 ≤ w.length := by
  have := moves_needed w start h
  have e : at' toExit start = 18 := by decide
  omega

end TU93
