/-
因果の図（DAG）と、バックドア基準の判定。

判定は関数として書いてあり、小さな図なら `decide` で型検査の中で評価できる。
-/
namespace StatCheck

/-- 有向グラフ。`(a, b)` は矢印 `a → b`。 -/
structure Dag (V : Type) where
  edges : List (V × V)

namespace Dag

variable {V : Type} [DecidableEq V]

/-- `v` の隣。`true` は `v → n`、`false` は `n → v`。 -/
def neighbors (g : Dag V) (v : V) : List (V × Bool) :=
  g.edges.filterMap fun (a, b) =>
    if a = v then some (b, true) else if b = v then some (a, false) else none

def children (g : Dag V) (v : V) : List V :=
  g.edges.filterMap fun (a, b) => if a = v then some b else none

/-- `frontier` から矢印をたどって着く頂点を `acc` に足す。 -/
def reachAux (g : Dag V) : Nat → List V → List V → List V
  | 0, _, acc => acc
  | fuel + 1, frontier, acc =>
    let next := (frontier.flatMap g.children).filter (fun v => !acc.contains v)
    match next with
    | [] => acc
    | _ => reachAux g fuel next (acc ++ next.eraseDups)

/-- `v` の子孫（`v` 自身は含まない）。 -/
def descendants (g : Dag V) (v : V) : List V :=
  reachAux g (g.edges.length + 1) [v] []

/-- `cur` から `target` までの、同じ頂点を二度通らない道。矢印の向きは問わない。 -/
def pathsAux (g : Dag V) (target : V) : Nat → V → List V → List (List (V × Bool))
  | 0, _, _ => []
  | fuel + 1, cur, visited =>
    (g.neighbors cur).flatMap fun (n, fwd) =>
      if visited.contains n then []
      else if n = target then [[(n, fwd)]]
      else (pathsAux g target fuel n (n :: visited)).map ((n, fwd) :: ·)

def paths (g : Dag V) (source target : V) : List (List (V × Bool)) :=
  pathsAux g target (g.edges.length + 1) source [source]

/-- 道が調整集合 `z` で閉じているか。 -/
def blocked (g : Dag V) (z : List V) : List (V × Bool) → Bool
  | (v, intoV) :: (w, fwd) :: rest =>
    -- `v` は道の途中の頂点。前から矢印が入り、次からも入るなら合流点。
    let collider := intoV && !fwd
    let here :=
      if collider then !(z.contains v) && !((g.descendants v).any z.contains)
      else z.contains v
    here || blocked g z ((w, fwd) :: rest)
  | _ => false

/-- 治療に矢印が入る道（バックドアの道）。 -/
def backdoorPaths (g : Dag V) (treatment outcome : V) : List (List (V × Bool)) :=
  (g.paths treatment outcome).filter fun p =>
    match p with
    | (_, fwd) :: _ => !fwd
    | [] => false

/-- バックドア基準（Pearl 2009, 定義 3.3.1）。
`z` が治療の子孫を含まず、治療に矢印が入る道をすべて閉じる。 -/
def backdoorOK (g : Dag V) (treatment outcome : V) (z : List V) : Bool :=
  !((g.descendants treatment).any z.contains)
    && (g.backdoorPaths treatment outcome).all (g.blocked z)

end Dag
end StatCheck
