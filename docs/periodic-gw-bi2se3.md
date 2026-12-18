# Four-device periodic GW for Bi₂Se₃ with spin–orbit coupling

This case uses five atoms, a 4 × 4 × 4 mesh, 16 imaginary times,
22 orbitals per atom and 660 screened coefficient blocks. It uses
complex FP64 throughout, with real FP64 storage for coefficients
whose imaginary components are exactly zero. The input and screening
thresholds are identical in both runs.

## Full calculation

The baseline uses LibGDLA `70be3e4`. Both versions use the LibRPA
`b249d7da` GW driver with one MPI rank per HIP device, four devices on
one node and seven physical cores per rank. Each version ran once on
a different node. Timings include input setup and output in the driver.
The contraction timer is part of Σc.

| Metric | Baseline | Extra row |
| --- | ---: | ---: |
| Driver time (s) | 3187.74 | 1992.88 |
| Σc time (s) | 2146.07 | 966.89 |
| LibGDLA contraction time (s) | 2020.33 | 828.40 |
| Busiest device peak (GiB) | 11.03 | 9.35 |
| Simultaneous four-device peak (GiB) | 41.76 | 34.67 |
| Host memory high-water mark (GiB) | 38.55 | 38.53 |
| Host memory sampled during Σc (GiB) | 31.68 | 33.62 |
| Total slices across 32 paired calls | 480 | 128 |
| Calls reusing W | 0 | 16 |
| Calls reusing X | 0 | 32 |

Device memory comes from sampling with a nominal two-second interval.
The first candidate sample was 0.22 s after driver entry. Both sampling
windows cover all four main stages. Transient spikes can fall between
samples. The job cgroup reports the host high-water mark. The largest
host sample during Σc increased by 1.94 GiB. Host usage during χ₀
still determines the overall peak. The per-device maximum and the
simultaneous total can occur at different times.

The largest absolute differences across 890,560 complex diagonal
self-energy entries, 1,024 mesh quasiparticle energies and 3,024 GW
path energies were 6.43e-12 Ha, 2.72e-10 eV and 1e-05 eV, respectively.
The KS and EXX path energies matched exactly.

## Isolated GW replay

One replay covers both spin channels at the first imaginary time,
including W and G setup. Each version runs in a separate MPI process
group on the same devices. The four-device comparison uses the first
pair and the mean of two subsequent pairs. The eight-device comparison
uses medians from four MPI launches per version in alternating order,
each with one first and one warm pair.

| Devices | First pair (s), baseline → new | Warm pair (s), baseline → new | Largest device sample (GiB), baseline → new |
| ---: | ---: | ---: | ---: |
| 4 | 128.378 → 55.098 | 126.946 → 53.553 | 11.36 → 9.02 |
| 8 | 42.240 → 42.229 | 40.938 → 40.888 | 8.81 → 8.81 |

On four devices each rank owns 400 output blocks. The private row
contains 320 and the shared row contributes 80. Each rank stored
135,123,120 real coefficients, including imports. The first pair
omitted 568 or 688 redundant remote W blocks per rank. The largest
mean exchange time per warm call went from 7.12 to 0.93 seconds.
The largest mean Close12 time rose from 3.19 to 3.45 seconds as the
reversed computation returned AO contributions. The shorter exchanges
and reduced work in the other stages outweighed this cost. The
eight-device case kept its original one-slice schedule.

## Row waves at eight and sixteen devices

The extra row only covered five atoms on four ranks. With eight ranks
the rank groups were 2, 2, 2, 1, 1. The two single-rank rows each held
320 blocks, while the other ranks held 160. Six of eight ranks then
waited about 275 s per run in agreement. Row waves (see
[automatic placement](contraction-tuning.md#automatic-compact-gw-placement))
give every rank 200 blocks in two passes. With sixteen ranks the
planner keeps the 4, 3, 3, 3, 3 groups. Waves were 1.6% slower there in
the replay at row cost zero.

The replay medians of four alternating launches per side, at the second
spin channel with W reused, are below. Both sides ran in one job on the
same nodes.

| Devices | Warm call, extra row (s) | Warm call, waves (s) |
| ---: | ---: | ---: |
| 4 | 29.75 | 29.76 (same layout) |
| 8 | 23.73 | 16.90 |
| 16 | 10.06 | 10.22 (waves forced) |

The full driver used the same inputs and placement as the four-device
run, with UCX across nodes. Each side ran once per device count, on
different nodes.

| Metric | 4 | 8, extra row | 8, waves | 16 (both) |
| --- | ---: | ---: | ---: | ---: |
| Driver time (s) | 1992.88 | 1443.57 | 1287.66 | 887.87 / 891.91 |
| χ₀ (s) | 770.7 | 489.36 | 491.13 | 331.34 / 331.63 |
| Σc (s) | 966.89 | 730.64 | 573.97 | 362.43 / 360.91 |
| LibGDLA contraction (s) | 828.40 | 640.58 | 485.46 | 301.73 / 300.96 |
| Largest rank products / agreement (s) | — | 520.6 / 35.1 | 367.6 / 7.1 | 200.4 / 13.5 |
| Smallest rank products / agreement (s) | — | 298.7 / 282.4 | 356.7 / 19.8 | 163.8 / 55.3 |
| Busiest device peak (GiB) | 9.35 | 8.92 | 8.79 | 7.57 / 7.59 |
| Host high-water mark per node (GiB) | 38.53 | 25.99 | 25.78 | 22.90 / 22.92 |

Relative to four devices the driver reaches 77% parallel efficiency on
eight devices (69% before) and 56% on sixteen. Σc alone reaches 84% and
67%. χ₀ reaches 78% and 58%. About 100 to 140 s of the driver lies
outside χ₀, W, Σc and exchange and does not shrink with more devices.
The busiest device stays near 8 to 9 GiB because every rank holds the full
W and the C it needs.

Waves changed the largest differences against the extra-row run by at most
3.7e-12 Ha over 1,781,350 self-energy values and 2e-11 in the
quasiparticle energies. The GW, KS and EXX path energies were identical.
The sixteen-device outputs were bitwise identical.

## Reproduction checks

Rebuild the LibRPA translation units that instantiate LibGDLA. Enable
paired compact spinor GW with CCL, spinor checks and automatic layout.
Set `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 7. Use the
[automatic row selection criteria](contraction-tuning.md#automatic-compact-gw-placement)
and check the actual plan in the full driver. The device memory already
in use at planning time can differ from an isolated replay.

For this input on four or eight devices, expect four slices per call, X reuse on both spin
channels and W reuse on the second channel. Only the eligible channel
restores 780 blocks per sign. Check both signs against the original
output by global block key. Changing the layout can change rounding.
