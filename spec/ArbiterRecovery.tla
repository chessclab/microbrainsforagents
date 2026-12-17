------------------------- MODULE ArbiterRecovery -------------------------
EXTENDS Naturals
CONSTANT Weak
VARIABLES lease, stale, trip, dwell, allow
vars == <<lease, stale, trip, dwell, allow>>

Init == /\ lease = 0 /\ stale = TRUE /\ trip = TRUE
        /\ dwell = 0 /\ allow = FALSE

\* One transition is one controller tick. Lease renewal is a trusted input.
Tick(fresh, watchdog, renew) ==
    /\ lease' = IF renew THEN 3 ELSE IF lease = 0 THEN 0 ELSE lease - 1
    /\ stale' = ~fresh
    /\ trip' = watchdog
    /\ dwell' = IF stale' \/ trip' \/ lease' = 0 THEN 0
                ELSE IF dwell < 2 THEN dwell + 1 ELSE 2
    /\ allow' = (lease' > 0 /\ ~stale' /\ ~trip' /\ (Weak \/ dwell' = 2))

Next == \E f, w, r \in BOOLEAN : Tick(f,w,r)
Spec == Init /\ [][Next]_vars
Safe == allow => (lease > 0 /\ ~trip /\ ~stale /\ dwell = 2)
Ready == dwell = 2 => allow
NeverReady == ~allow
=============================================================================
