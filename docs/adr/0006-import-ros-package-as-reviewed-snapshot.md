---
status: accepted
---

# Import the ROS 2 package as a reviewed snapshot, without its history

The ROS 2 bridge from the separate `rtcosmik_ros` repository is imported once under `ros2/rtcosmik_ros` as a single snapshot commit of a pinned upstream commit. The commit message records the upstream repository, SHA and attribution. The maintainer runs and reviews the import. The imported tree must be byte-identical to the pinned commit, with no fixes. Every correction is its own later change:
- licence file and maintainer metadata
- missing package dependencies
- the generated scaled URDF that is committed and rewritten at runtime
- dead or racy code paths
- the Docker and colcon integration

The old repository stays untouched and available until the in-repository build is verified. Whether it then gets a pointer to the new location or is archived is for the maintainer and the organisation to decide. Only one active source may exist after the transition.

## Considered options

- **A non-squashed `git subtree` import keeping the upstream history.** We rejected it. The history is short and of little value to keep, and the snapshot keeps the public history simpler.
