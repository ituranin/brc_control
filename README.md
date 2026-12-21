brc_control
===========

This package is an autonomous controller for brc-sim. It uses a BEV road segmentation to get the target heading from the centerline of the road. Speed is controlled via a software radar that works on the BEV and gets the target speed based on distance to road border.

## Compilation and start

Use the following commands in your ros workspace folder. Make sure that this repo is placed in the src folder of the workspace.

```
colcon build --packages-select brc_control
source install/setup.bash
```

```
ros2 run brc_control control
```

### Preconditions

To use it in combination with the simulation you need to clone the brc-sim repository. To set up everything correctly please follow its ReadMe file. 

To then start the simulation enter these commands:

Start gazebo with the default track in a fresh terminal: 

```
cd <path_to>/brc-sim
gz sim worlds/default.sdf
```

Spin up the ROS-Gazebo bridge in another terminal:

```
cd <path_to>/brc-sim
ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=config/bridge.yaml
```

Then start the control node with:

```
cd <path_to>/brc_control
ros2 run brc_control control
```

To analyse the internal algorithm use the provided config for rviz:
```
cd <path_to>/brc_control
rviz2 -d configs/brc-visu.rviz
```
