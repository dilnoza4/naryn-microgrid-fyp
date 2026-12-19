# Testbed wiring

This is the wiring plan for the indoor testbed (not built yet).
The same 10 steps are shown interactively in the simulator:
<https://dilnoza4.github.io/naryn-microgrid-fyp/> → **How the testbed is built** → **① Build it**.

Design changes after a hardware review: **two ESP8266 boards** (one for sensors,
one for the relay), a **3 V relay** (a 5 V module may not switch from a 3.3 V pin),
and **no separate power meter** (KWS-1802C removed).

## Parts

| Part | Role |
|---|---|
| Solar panel 100 W, 12 V | the only energy source (about 22 V open circuit, about 6 A short circuit) |
| PWM charge controller, 12 V | charges the battery and feeds the load output |
| Battery 12 V | stores energy for the night |
| Raspberry Pi 4B + 5.1 V 3 A USB-C supply | logger (SQLite), 24 h forecast, controller |
| ESP8266 #1 (NodeMCU) | reads all sensors every minute, sends one line to the Pi over USB |
| ESP8266 #2 (NodeMCU) | receives on/off commands from the Pi over USB, drives the relay |
| INA219 #1 (address 0x40, 0.01 Ω shunt) | panel voltage and current |
| INA219 #2 (address 0x41, A0 pads bridged) | battery voltage only |
| 2 × DS18B20 + 4.7 kΩ resistor | battery and box temperature (one shared data wire) |
| LDR + 10 kΩ resistor | light level on A0 (snow check: light but no panel power) |
| Relay module 3 V (SRD-03VDC), high-level trigger | switches the 12 V lamp |
| 12 V lamp, about 10 W | the switched load |
| Fuses F1 10 A, F2 15 A, F3 5 A, F4 1 A | protection on every 12 V wire |

## Pin map

**ESP8266 #1 (sensor board)**

| Pin | Connects to |
|---|---|
| 3V3 | 3V3 of both INA219, VDD of both DS18B20, one leg of the LDR, the 4.7 kΩ pull-up |
| GND | GND of both INA219 and both DS18B20, the 10 kΩ resistor, battery − (common ground) |
| D1 (SCL) | SCL of both INA219 |
| D2 (SDA) | SDA of both INA219 |
| D5 | DQ (data) of both DS18B20, with 4.7 kΩ to 3V3 |
| A0 | middle point of the LDR / 10 kΩ divider |
| USB | Raspberry Pi (sensor data, appears as /dev/ttyUSB0) |

**ESP8266 #2 (relay board)**

| Pin | Connects to |
|---|---|
| 3V3 | relay VCC |
| D6 | relay IN |
| GND | relay GND and the common ground |
| USB | Raspberry Pi (relay commands, appears as /dev/ttyUSB1) |

## Order of connection (same as the simulator)

| Step | Connect | Note |
|---|---|---|
| 0 | Lay out all parts | **Safety:** cover the panel, take every fuse out |
| 1 | Battery + → F2 (15 A) → controller BAT+; battery − → BAT− | battery first: the controller detects 12 V |
| 2 | LOAD+ → F3 (5 A) → relay COM; relay NO → lamp +; lamp − → LOAD− | NO = lamp off when the relay has no power |
| 3 | Battery − → ESP8266 #1 GND | one common ground for 12 V and 3.3 V |
| 4 | ESP8266 #1 3V3, GND, D2 (SDA), D1 (SCL) → both INA219 | bridge A0 on INA219 #2 → address 0x41 |
| 5 | ESP8266 #1 3V3, D5, GND → both DS18B20; 4.7 kΩ between DQ and 3V3 | one probe on the battery, one in the box |
| 6 | 3V3 → LDR → A0; A0 → 10 kΩ → GND | light reading 0–1023 |
| 7 | ESP8266 #2 3V3 → relay VCC; D6 → relay IN; GND → relay GND → common ground | 3 V relay module |
| 8 | Battery side of F2 → F4 (1 A) → INA219 #2 IN | join IN+ and IN−: voltage only |
| 9 | Panel + → F1 (10 A) → INA219 #1 IN+; IN− → PV+; panel − → PV− | **panel last**, then fuses in, uncover |
| 10 | Both ESP8266 → Pi by USB; USB-C supply → Pi | two serial ports on the Pi |

## Safe state

The relay is wired **normally open**. If ESP8266 #2, its USB cable or the Pi stops,
D6 goes low, the relay opens and the lamp switches off. The Pi is rated only above 0 °C,
so the box temperature is logged by the second DS18B20.
