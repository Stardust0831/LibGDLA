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

## Reproduction checks

Rebuild the LibRPA translation units that instantiate LibGDLA. Enable
paired compact spinor GW with CCL, spinor checks and automatic layout.
Set `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 7. Use the
[automatic row selection criteria](contraction-tuning.md#automatic-compact-gw-placement)
and check the actual plan in the full driver. The device memory already
in use at planning time can differ from an isolated replay.

For this input, expect four slices per call, X reuse on both spin
channels and W reuse on the second channel. Only the eligible channel
restores 780 blocks per sign. Check both signs against the original
output by global block key. Changing the layout can change rounding.
