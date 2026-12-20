# RViz visualization

From the `brc_control` directory, after sourcing your ROS workspace:

```bash
rviz2 -d configs/brc-visu.rviz
```

The necessary elements can be display as follows. Keep the fixed frame set to `brc_vehicle`.

To display the resulting track layout which comes out of the sensor:

1. In RViz, click **Add** > **By topic**.
2. Select **Map** under `/debug/track` and click **OK**.

To display the centerline points passed to the steering controller:

1. In RViz, click **Add** > **By topic**.
2. Select **Marker** under `/debug/centerline` and click **OK**.

Save the RViz configuration if you want to keep the display.
