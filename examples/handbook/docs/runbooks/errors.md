# Error codes

Robots and the fleet console report errors with an LR- code. The most common ones:

## LR-2207 Firmware mismatch

The robot's firmware is older than the controller expects. Schedule an OTA update from the fleet
console; the robot stays in safe mode until it is done.

## LR-4012 Session token expired

The robot's session with the fleet console expired. It renews by itself within a minute; if it does
not, restart the network module.

## LR-5003 Motor controller over temperature

A joint motor controller passed 85 C and the arm stopped to protect itself. Check that the cabinet fan
spins and the air filter is clean, wait ten minutes, and resume. Three of these in a day mean a service
visit.

## LR-6100 Emergency stop pressed

Someone pressed an emergency stop. Find out why before releasing it.
