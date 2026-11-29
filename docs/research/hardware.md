# Swarm Brain — Hardware Research and Bill of Materials

Status: draft v1, 2026-11-28. Prices in USD from vendor pages on that date; they move. Tags: **[V]** VERIFIED (link), **[A]** ASSUMED, **[NV]** NEEDS VERIFICATION.

**No hardware is flown before the M1 simulation gate passes.** You may still order early for shipping lead time. Note that several items show "re-stocking soon" at RobotShop today [V](https://robotshop.com/products/bitcraze-crazyflie-21-brushless).

---

## 1. Platform choice (plain English)

### Crazyflie 2.1 Brushless — recommended
- 27 g open-source micro drone with a radio link and Bluetooth [V](https://uk.robotshop.com/products/crazyflie-21-brushless-version-open-source-micro-quadcopter-drone).
- About 10 min flight time and 40 g recommended payload [V](https://www.unmannedtechshop.co.uk/fr/products/crazyflie-2-1-brushless-hacker-drone).
- Ships with 5 prop guards [V](https://robotshop.com/products/bitcraze-crazyflie-21-brushless).
- $480 on the Bitcraze store [V](https://store.bitcraze.io/products/crazyflie-2-1-brushless).
- Why: brushless motors survive crashes better than brushed ones, the extra payload leaves room for a camera deck later, and the flight time is longer.

### Crazyflie 2.1+ (brushed) — budget option
- $240 at RobotShop [V](https://www.robotshop.com/products/bitcraze-crazyflie-21); Bitcraze direct price [NV].
- Flight time is shorter, about 7 min [NV], and brushed motors wear out.
- It is what most published swarm work flew (Crazyswarm, QuadSwarm-era papers) [A].

### Rejected
- **ESP32 drones (ESP-Drone etc.):** cheap, but no mature swarm stack, no positioning ecosystem, and no sim models tied to them [A].
- **PX4 quads (250 mm+):** far too dangerous and loud for a small indoor room, and overkill for coordination research [A].

### Onboard compute
- STM32F405 MCU, ~192 KB RAM [NV].
- Small attention-based swarm policies have already run onboard a Crazyflie 2.1 [V](https://arxiv.org/html/2309.13285v2).
- An LLM obviously cannot run onboard. It stays on the laptop.

## 2. Positioning (how each drone knows where it is)

Each drone must know its position in a **shared** frame, or the team cannot split a room.

- **Lighthouse — recommended.**
  - Two SteamVR base stations sweep infrared light across the room; a deck on each drone computes its own position onboard.
  - Tracking volume up to 5×5×2 m, below 10 cm accuracy in flight [V](https://store.bitcraze.io/products/lighthouse-explorer-bundle-crazyflie-2-1-brushless).
  - Deck $95 [V](https://store.bitcraze.io/products/lighthouse-positioning-deck); base station max range 5 m [V](https://store.bitcraze.io/products/lighthouse-v2-base-station).
  - It scales to any number of drones at no extra infrastructure cost, and computes position onboard, so no ground link is needed for positioning.
- **Flow deck v2 ($63 [V](https://robotshop.com/products/bitcraze-crazyflie-2x-flow-deck-v2)) — not enough alone.**
  - It measures height and motion relative to the floor below it [V, same link].
  - Each drone drifts in its own frame, so there is no shared map. Good for single-drone hover tests only.
- **Loco UWB — not recommended.** Radio anchors; the deck is ~$129 at RobotShop [V](https://ca.robotshop.com/products/seeedstudio-crazyflie-21-version-open-source-micro-quadcopter-drone), plus 6–8 anchors [A]. Costlier and less accurate than Lighthouse for a single room [A].
- **Motion capture (Vicon/OptiTrack) — free only if a Northeastern lab lends it.** Best accuracy, but tens of thousands of dollars to buy [A]. Worth asking around.

## 3. Radio and ground link

- **Crazyradio 2.0:** a USB dongle that talks to every drone on one channel. It is in every Bitcraze bundle [V](https://store.bitcraze.io/products/lighthouse-explorer-bundle-crazyflie-2-1-brushless).
  - Standalone price [NV]. Derived estimate: the explorer bundle list price ($1,098) minus drone ($480) and deck ($95) leaves $523 for 2 base stations + 1 radio, so roughly $240 per base station and $40 per radio [A].
- **One radio handles 5 drones easily.** A group runs 20–25 per radio [V](https://dynamicswarms.github.io/ds-crazyflies/crazyflie.html). Buy 2 anyway (spare, plus a separate channel if interference appears) [A].
- **Software on the laptop:**
  - **Crazyswarm2** is the standard ROS 2 swarm stack, but it **runs on Ubuntu only** (22.04 with Humble/Iron, 24.04 with Jazzy) [V](https://imrclab.github.io/crazyswarm2/installation.html).
  - **cflib** (Python) works from macOS with a Crazyradio [V](https://www.robotshop.com/products/bitcraze-crazyflie-21).
  - **Recommendation:** build the M2 sim/real bridge on **cflib directly from your Mac**. That avoids learning ROS 2 until there is a reason to. Move to Crazyswarm2 only if we need its tooling (needs an Ubuntu machine; not a VM, because VMs add latency [V, same Crazyswarm2 link]). This becomes an ADR.

## 4. Bill of materials

Prices are Bitcraze store unless noted. "~" means derived or assumed.

### Option A: Crazyflie 2.1 Brushless + Lighthouse — recommended

| Item | Unit | 3 drones | 5 drones | Source |
|---|---|---|---|---|
| Crazyflie 2.1 Brushless | $480 | 3 → $1,440 | 5 → $2,400 | [V](https://store.bitcraze.io/products/crazyflie-2-1-brushless) |
| Lighthouse positioning deck | $95 | $285 | $475 | [V](https://store.bitcraze.io/products/lighthouse-positioning-deck) |
| Lighthouse V2 base station | ~$240 | 2 → ~$480 | 2 → ~$480 | price [A], derived from bundle |
| Crazyradio 2.0 | ~$40 | 2 → ~$80 | 2 → ~$80 | price [A] |
| Spare 350 mAh LiPo | $12 | 6 → $72 | 10 → $120 | [V](https://store.bitcraze.io/collections/spare-parts) |
| Spare brushless motor | $20 | 4 → $80 | 8 → $160 | [V, same link] |
| Spare legs + guards (5-pack) | $10 | 3 → $30 | 5 → $50 | [V, same link] |
| Tripods/stands for base stations | ~$30 | ~$60 | ~$60 | [A] |
| Netting, tape, foam mats, e-stop button | — | ~$200 | ~$250 | [A] |
| **Total (before shipping/tax)** | | **≈ $2,730** | **≈ $4,080** | |

**Shortcut:** start with the Lighthouse explorer bundle (Brushless) at $1,050, which includes 2 base stations, 1 deck, 1 drone and 1 radio [V](https://store.bitcraze.io/products/lighthouse-explorer-bundle-crazyflie-2-1-brushless). Then add drones and decks individually.

### Option B: Crazyflie 2.1+ (brushed) + Lighthouse — budget

| | 3 drones | 5 drones |
|---|---|---|
| Drones at $240 [V RobotShop] | $720 | $1,200 |
| Decks, base stations, radios as above | ~$845 | ~$1,035 |
| Batteries, spare motors, guards, net, misc | ~$300 | ~$420 |
| **Total** | **≈ $1,870** | **≈ $2,650** |

**Reference point:** the Lighthouse swarm bundle (10× CF 2.1+, 10 decks, 2 base stations, 3 radios, 20 batteries) is $3,850 [V](https://store.bitcraze.io/products/lighthouse-swarm-bundle-21). That is ~$385 per fully equipped drone, cheaper per unit than buying 5 individually, if budget and room allow.

### Later, only if real perception is pursued (not M1, not M2)

- AI deck (GAP8 + camera, for onboard red-box detection): ~$279 at RobotShop [V](https://ca.robotshop.com/products/seeedstudio-crazyflie-21-version-open-source-micro-quadcopter-drone).
- Brushless payload of 40 g allows it [V](https://www.unmannedtechshop.co.uk/fr/products/crazyflie-2-1-brushless-hacker-drone).
- Until then, the "red box" is a known position revealed when a drone's simulated sensor footprint covers it. In real flights, a Lighthouse-tracked marker or a pre-surveyed position fakes detection.

## 5. Flight budget (quantified)

- ~10 min per battery (brushless) [V](https://www.unmannedtechshop.co.uk/fr/products/crazyflie-2-1-brushless-hacker-drone). Plan for ~7 usable minutes with a landing reserve [A].
- With 2 batteries per drone: about 14 usable flight-minutes per drone per charge cycle. Charge time ~40 min at 500 mA [A/NV].
- One "search the room" trial ≈ 1–2 min, so about 4–6 trials per battery set [A].
- An eval of 20 real trials therefore needs roughly 2 sessions.

## 6. Indoor safety notes

- Sub-250 g indoor flight is generally outside FAA airspace rules [A]. **Northeastern facilities policy for indoor drone use is unknown** [NV]; ask before flying in any university space.
- Minimum flying space: Lighthouse tops out at 5×5×2 m [V]. A 4×4 m clear area with 2.5 m ceiling is a workable minimum for 3–5 drones [A].
- Full checklist in docs/safety.md (Phase 1).
