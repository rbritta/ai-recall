# Error code catalog

Every LR- code the robots can report, by subsystem. The common ones have longer notes in the error codes runbook.

## Motor controller

### LR-5001 Motor controller undervoltage

The supply to a joint motor controller dropped below 40 V. Check the cabinet power supply and its fuse.

### LR-5002 Motor controller overcurrent

A joint drew more current than its limit, usually from a collision or a jammed gearbox. Inspect the joint before resuming.

### LR-5004 Motor controller encoder fault

The joint encoder stopped reporting. Reseat the encoder cable at the joint; replace the cable if it happens again.

### LR-5005 Motor controller brake not released

The joint brake did not release on start. Cycle power; if it repeats, the brake coil needs a service visit.

### LR-5006 Motor controller communication lost

The controller lost the bus link to a joint. Check the daisy-chain cable between joints three and four first.

### LR-5007 Motor controller firmware checksum

The joint firmware failed its checksum on boot. Reflash the joint from the service menu.

## Gripper

### LR-3101 Gripper no air pressure

The pneumatic gripper sees less than 4 bar. Check the compressor and the quick coupling.

### LR-3102 Gripper object slipped

The part slipped out during a move. Increase grip force or slow down the move.

### LR-3103 Gripper jaw stuck

The jaws did not reach the commanded position. Clean the guide rails.

### LR-3104 Gripper tool not recognized

The tool flange does not recognize the attached tool. Check the tool ID chip contacts.

## Vision

### LR-7201 Vision camera not found

The vision camera is not on the network. Check its PoE port on the switch.

### LR-7202 Vision calibration expired

The camera-to-robot calibration is older than 90 days. Run the calibration routine with the checkerboard.

### LR-7203 Vision no part detected

The camera found no part in the pick area. Check the lighting and the part feeder.
