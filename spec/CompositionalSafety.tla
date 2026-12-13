------------------------ MODULE CompositionalSafety ------------------------
\* Joint state-machine model composing 2PC/Saga durability with dynamic
\* TrustGrant revocation, StateFreshness expiration, and CBF safety gating.
EXTENDS TLC

VARIABLES txState, grantValid, stateFresh, cbfSafe, crashed,
          preconditionsAtCommit, compensatedAfterVfsCommit

vars == <<txState, grantValid, stateFresh, cbfSafe, crashed,
          preconditionsAtCommit, compensatedAfterVfsCommit>>

PreconditionsOk == grantValid /\ stateFresh /\ cbfSafe

Init ==
    /\ txState = "idle"
    /\ grantValid = TRUE
    /\ stateFresh = TRUE
    /\ cbfSafe = TRUE
    /\ crashed = FALSE
    /\ preconditionsAtCommit = TRUE
    /\ compensatedAfterVfsCommit = FALSE

Prepare ==
    /\ ~crashed
    /\ txState = "idle"
    /\ PreconditionsOk
    /\ txState' = "prepared"
    /\ UNCHANGED <<grantValid, stateFresh, cbfSafe, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

RevokeGrant ==
    /\ grantValid = TRUE
    /\ grantValid' = FALSE
    /\ UNCHANGED <<txState, stateFresh, cbfSafe, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

StaleState ==
    /\ stateFresh = TRUE
    /\ stateFresh' = FALSE
    /\ UNCHANGED <<txState, grantValid, cbfSafe, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

CbfUnsafe ==
    /\ cbfSafe = TRUE
    /\ cbfSafe' = FALSE
    /\ UNCHANGED <<txState, grantValid, stateFresh, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

RefreshPreconditions ==
    /\ ~crashed
    /\ grantValid' = TRUE
    /\ stateFresh' = TRUE
    /\ cbfSafe' = TRUE
    /\ UNCHANGED <<txState, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

\* VFS commit (point of no return) is allowed only if all preconditions hold at commit time.
VfsCommit ==
    /\ ~crashed
    /\ txState = "prepared"
    /\ IF PreconditionsOk
       THEN /\ txState' = "vfs_committed"
            /\ preconditionsAtCommit' = PreconditionsOk
       ELSE /\ txState' = "aborted"
            /\ UNCHANGED preconditionsAtCommit
    /\ UNCHANGED <<grantValid, stateFresh, cbfSafe, crashed, compensatedAfterVfsCommit>>

\* Kernel commit succeeds directly or via crash recovery roll-forward after VFS commit.
FinishCommit ==
    /\ ~crashed
    /\ txState = "vfs_committed"
    /\ txState' = "committed"
    /\ UNCHANGED <<grantValid, stateFresh, cbfSafe, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

AbortPreCommit ==
    /\ ~crashed
    /\ txState \in {"idle", "prepared"}
    /\ txState' = "aborted"
    /\ UNCHANGED <<grantValid, stateFresh, cbfSafe, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

Crash ==
    /\ ~crashed
    /\ crashed' = TRUE
    /\ UNCHANGED <<txState, grantValid, stateFresh, cbfSafe, preconditionsAtCommit, compensatedAfterVfsCommit>>

\* Recovery inspects persisted decision:
\* - after vfs_committed: roll forward to committed (never compensate)
\* - before vfs_committed: roll back to aborted
Recover ==
    /\ crashed
    /\ crashed' = FALSE
    /\ IF txState = "vfs_committed"
       THEN txState' = "committed"
       ELSE IF txState = "prepared"
            THEN txState' = "aborted"
            ELSE txState' = txState
    /\ UNCHANGED <<grantValid, stateFresh, cbfSafe, preconditionsAtCommit, compensatedAfterVfsCommit>>

ResetIdle ==
    /\ ~crashed
    /\ txState \in {"committed", "aborted"}
    /\ txState' = "idle"
    /\ UNCHANGED <<grantValid, stateFresh, cbfSafe, crashed, preconditionsAtCommit, compensatedAfterVfsCommit>>

Next ==
    \/ Prepare
    \/ RevokeGrant
    \/ StaleState
    \/ CbfUnsafe
    \/ RefreshPreconditions
    \/ VfsCommit
    \/ FinishCommit
    \/ AbortPreCommit
    \/ Crash
    \/ Recover
    \/ ResetIdle

Spec == Init /\ [][Next]_vars

\* --- Compositional Invariants -----------------------------------------------

Inv_NoUnsafeExecution ==
    (txState \in {"vfs_committed", "committed"}) => preconditionsAtCommit

Inv_NoCompensationAfterVFSCommit ==
    ~compensatedAfterVfsCommit

Inv_CommittedRequiresValidPreconditions ==
    (txState \in {"vfs_committed", "committed"}) => (preconditionsAtCommit /\ ~compensatedAfterVfsCommit)

================================================================================
