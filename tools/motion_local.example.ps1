# The motion research scripts' local settings (tools\motion_common.ps1). Copy to tools\motion_local.ps1 (not in
# git) and set what differs on this machine.

# The timing lock every build and timed run holds: one path shared by every agent and worktree on the machine.
# $ZlcMotionTimingLock = 'D:\shared\TIMING.lock'

# Who holds it (written into the lock's owner.txt), e.g. the work line's name.
# $ZlcMotionLockOwner = 'solve'

# Minutes after which a lock left behind counts as stale and is removed.
# $ZlcMotionLockStaleMinutes = 7
