# Third-party notice: AgiBot X2 Ultra model

The robot model in this directory is not original to holosoma. It is derived from the
x2_lab copy of the model (`x2_lab/src/x2_lab/assets/data/x2_ultra/`), which in turn
redistributes the files below.

| File(s) | Origin | License |
|---|---|---|
| `meshes/*.STL` | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) (X2 Ultra MJCF/URDF), as redistributed in [RoboJuDo-Plus](https://github.com/chifongip/RoboJuDo-Plus) `assets/robots/x2/x2.xml` (commit `cc935b4`); decimated here to at most 10k faces | Mulan PSL v2 - see `licenses/LICENSE-MulanPSL2-agibot_x2_urdf.txt` |
| `x2_ultra_29dof.xml`, `x2_ultra_29dof.urdf` | RoboJuDo-Plus `assets/robots/x2/x2_simplified.xml` (commit `cc935b4`): the AgiBot model with capsule collision primitives and foot capsules added by the RoboJuDo-Plus authors; modified as listed in `README.md` | CC BY 4.0, Copyright (c) 2025 HansZ8 (RoboJuDo) and RoboJuDo-Plus contributors - see `licenses/LICENSE-CC-BY-4.0-RoboJuDo-Plus.txt` |
| joint armature / friction values | x2_lab `x2_sysid_params.yaml` (measured on the real robot, 2026-10-16) | x2_lab (BSD-3-Clause) |
| pelvis inertial, joint velocity limits | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) `X2_URDF-v1.3.0/x2_ultra.urdf`; numbers only | Mulan PSL v2 |
| waist pitch / roll torque limit (24 N m) | AgiBot motor datasheet value as recorded in `meetsitaram/GR00T-WholeBodyControl-X2` (`gear_sonic/config/robot_plant/x2_ultra.yaml`); a number only, no file copied | — |

The same notice applies to the retargeting copies under
`src/holosoma_retargeting/holosoma_retargeting/models/x2/`.

Note on the RoboJuDo-Plus license: its `LICENSE` file states CC BY 4.0, while the README
badge of both RoboJuDo and RoboJuDo-Plus shows CC BY-NC 4.0. This notice follows the
`LICENSE` file; confirm with the upstream authors before any commercial redistribution.
