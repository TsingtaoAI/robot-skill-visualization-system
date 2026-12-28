# Verification and field acceptance

> The application results below refer to the release baseline. Commission the compact edition on the receiving Jetson and check inference with the selected system or private libraries before field acceptance.

[Overview](../README.md) · [Installation](INSTALLATION.md) · [Source map](SOURCE_MAP.md)

**Release candidate pending field acceptance.** Review the open checks with the receiving team. No end-to-end acceptance test of this assembled delivery has been completed on the recipient's robot.

## Recorded offline results

| Check | Result | What the result covers |
| --- | --- | --- |
| Current Python suite | 806 passed | Application behavior and packaging on Linux x86-64, CPython 3.11 |
| Historical comparison | 10 assertion failures and 1 error | Eleven older expectations, detailed below |
| Browser tests | 18 files passed and 24 scripts parsed | DOM behavior with test data and Node.js 24 |
| Person following | 26 passed and 1 skipped | The native policy case needs the Jetson acados solver |
| Depth quality | C++ test passed | Synthetic close subjects, sparse samples and mixed foreground and background |
| Workstation startup | 7 services and 8 read-only requests succeeded | Local service status and the following page in isolation, without live robot access |
| Deployment staging | Passed | Archive check, model extraction and generation of the Jetson application tree |

Full ARM64 compilation of the combined installation, real camera timing, cloud responses, speaker playback, obstacle response and motion still require target-machine checks. A screenshot of a mock session cannot establish performance.

## Known discrepancies

The eleven historical cases retain their older assertions under the `historical_` prefix. They run separately from current-behavior tests. The full Python verification command reports failure while either group fails.

| Area | Observed discrepancy | Action before sign-off |
| --- | --- | --- |
| [Identity association](../sec_person/test_identity_assist.py) | Five failures involving crowding, changed features, temporary loss, late reviews and approval lifetime | Cross two participants, then let the selected guest leave. Confirm the other person cannot inherit the greeting, turn or guidance. |
| [Identity messages](../sec_person/test_identity_diagnostics.py) | One failure expecting an older 350 ms message | Compare the displayed reason with the event timeline. Distinguish waiting from rejection or service failure. |
| [Turning](../sec_slam2d/test_turn_drift.py) and [localization holds](../sec_slam2d/test_localization_hold.py) | Three failures and one missing `event` error around pose correction, turn review and waiting | Record odometry, map pose and stop requests during a turn. Confirm that a manual cancellation takes precedence and a correction cannot declare a false arrival. |
| [Inspection position](../sec_inspection/test_stateful_position.py) | One failure when the map pose changes by 0.81 m while odometry remains stationary | Compare a real translation with a map-frame correction. Verify the photo belongs to the intended waypoint. |

## Reproduce the software checks

After setting up the workstation environment, run these commands from the extracted folder. They require no robot. The following suite can skip its native test on x86-64. Node.js 24 and npm are only required for the browser checks. A clean npm installation needs access to the package registry or a matching local cache.

```bash
.venv/bin/python -B ops/verify.py --suite current
.venv/bin/python -B -m unittest discover -s follower/robot -p 'test*.py'
npm ci --ignore-scripts
npm test
g++ -std=c++17 sec_person/robot/test_depth_quality.cpp -o /tmp/go2-test-depth
/tmp/go2-test-depth
```

Run the historical cases explicitly and retain their output. A nonzero exit is expected with the recorded discrepancies. Running `ops/verify.py` with no suite argument includes both groups.

```bash
.venv/bin/python -B ops/verify.py --suite historical
```

## Field checklist

All rows below are pending. Begin with stationary checks. Only a trained on-site operator should authorize motion, in an isolated area with the physical remote available. Use a movable soft obstacle for avoidance tests. If the robot moves unexpectedly, loses control or confuses participants, stop that test and preserve its evidence.

| ID | Exercise | Evidence to collect |
| --- | --- | --- |
| 01 | Map a loop, save and reopen it. | Check wall continuity, the occupancy grid and pose graph. |
| 02 | Extend a saved map and save the result. | Compare the overlap and new region. Verify the original is recoverable. |
| 03 | Edit a duplicate and reopen both maps. | Confirm only the intended cells changed. |
| 04 | Add, rename and rotate a waypoint. Reopen the editor. | Confirm position, heading and route order persist. |
| 05 | Initialize and relocalize at a corridor, doorway and open area. | Compare measured walls with the static map, including the map boundary. |
| 06 | Plan to reachable and blocked destinations. Cancel an active run. | Record goal error, rejection reason and stop response. |
| 07 | Execute several waypoints with turns, then stop mid-route. | Check order, final heading and absence of unintended replay. |
| 08 | Move a soft obstacle into the path in a clear area, then repeat at a narrow entrance. | Measure response time, minimum clearance and recovery. |
| 09 | Test conflicting commands, an expired request and cancellation. | Record owner, timestamps and output after stopping. |
| 10 | Register, edit and delete a consenting test visitor. | Verify permissions and image retention. |
| 11 | Test one guest, a distractor, crossing paths and short occlusions. | Verify that approval cannot transfer to the wrong person. |
| 12 | Mount the D435i rearward and deploy one reception task. | Check waiting, front confirmation, greeting, turn and rear confirmation without redeploying. |
| 13 | Guide to two or more stops. Vary range and briefly obstruct the depth view. | Verify pauses, spoken introductions, automatic continuation and final stop. |
| 14 | Inspect a waypoint from several headings. | Check the photo, location, analysis and error record. Skip external transmission without approval. |
| 15 | Preview speech and trigger an arrival announcement. | Check the physical speaker, volume changes, stop behavior and duplicate playback. |
| 16 | Compare console camera, map, LiDAR, battery, temperature and log views. | Confirm freshness and disconnect indicators. |
| 17 | Test browser refresh, a short link interruption and a restart separately. | Check task identity and whether the robot waits, resumes or terminates. Confirm commands are never replayed blindly. |
| 18 | Mount the D435i forward. Check observation, then supervised turning, walking, corners, loss and stop. | Record selected identity, forward depth, physical clearance and actual stop. |

## When something goes wrong

| Symptom | First check |
| --- | --- |
| Console is unavailable | Check `go2-workstation.target`, the private URL, the individual user services and `ssh -G sec-go2`. |
| Rear camera does not produce a frame | Check USB, camera serial, direction, competing owners, native libraries and `observer.sock`. |
| Green box but guidance waits | Compare guest binding, valid depth and observation time in `guest_evidence.json`. The current rear tracker checks approximately 0.8 to 4 m and a bearing within 50 degrees. |
| Following is unavailable | Check camera binding, observation state, visible target, valid depth, motion authorization and whether localization still owns control. |
| LiDAR walls disagree with the map | Stop motion. Check the map, pose, stationary scan and odometry before relocalizing. |
| Speaker is silent | Check both voice files, `sec_voice/data/piper.log`, the ALSA device and SSH audio transfer. |
| Task has paused after reconnecting | Check the robot boot ID, current run and reason for the stop before issuing another task. |

## Acceptance record

For each exercise, record the software version, robot and firmware, map revision, camera orientation, operator, date, conditions, measurement and decision. Agree on measurable acceptance criteria with the receiving team before motion tests. Keep private evidence under site control and use reference IDs in the shared record.

| ID | Measured result | Evidence ID | Decision | Operator and reviewer | Date |
| --- | --- | --- | --- | --- | --- |
| | | | | | |
