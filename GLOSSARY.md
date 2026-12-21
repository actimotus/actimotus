# ActiMotus

ActiMotus finds what a person does in each second of the day, from the signal of accelerometers worn on the body. These are the words that the documentation and the docstrings use.

## Language

### Sensors

**Sensor**:
The accelerometer a person wears on the body, for example on the thigh. "Accelerometer" means the same.
_Avoid_: device, monitor

**Placement**:
Where on the body a sensor is worn, for example the front of the right thigh.
_Avoid_: position, site, mount

**Orientation**:
Which way a sensor faces at its placement, compared with the orientation ActiMotus expects. A sensor on the thigh has 16 realistic orientations.
_Avoid_: mount, flip

**Orientation detection**:
Finding the orientation of a sensor in each part of a recording, and turning its signal back to the expected orientation.
_Avoid_: orientation correction, flip detection, mount detection

**Trunk sensor**:
The sensor worn on the trunk, on the upper or lower back. It gives the angle of the trunk.
_Avoid_: back sensor

**Gravitational calibration**:
Correcting a sensor's own errors with gravity, so that it reads 1 g at rest.
_Avoid_: calibration (alone)

**Calibration period**:
A period when the person stands upright in a set pose, used to find the reference angle of a sensor.
_Avoid_: reference period, calibration (alone)

**Reference angle**:
The angle a sensor shows while the person stands upright. ActiMotus measures later angles from it.

### The body

**Angle**:
How a body part is turned in space, for example a thigh that is upright or level.
_Avoid_: orientation

### Activities

**Activity**:
What a person does in one second, for example sitting or walking. Each second has one activity, and non-wear is one of them.
_Avoid_: posture, behavior, class

**Exposure**:
The time in one activity or a group of activities, or a count such as how often a person stands up, over a window such as a day. For example, sitting per day.
_Avoid_: summary

**Bicycling**:
Riding a bicycle, found from the thigh sensor.
_Avoid_: cycling

**Stair climbing**:
Walking up stairs. Walking down stairs is not found as stair climbing.
_Avoid_: stairs, climbing
