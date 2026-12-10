# Programming Assignment: Parallel Proof-of-Work Nonce Discovery Using OpenMP and CUDA

**Course:** Parallel and Distributed Computing  
**Level:** Undergraduate  
**Total Marks:** 100  
**Duration:** 2 weeks  
**Programming Language:** C/C++  
**Parallel Programming Frameworks:** OpenMP and NVIDIA CUDA  
**Assignment Type:** Individual or pair programming

## 1. Introduction

Blockchain systems employ a computational mechanism known as **Proof of Work (PoW)**, where a miner searches for a *nonce* that produces a cryptographic hash satisfying a predefined difficulty requirement.

Nonce discovery involves evaluating many independent candidate values, making it an excellent example of an **embarrassingly parallel problem**.

In this assignment, students will compare two parallel computing approaches:

- **OpenMP:** Shared-memory parallel programming using multiple CPU cores.
- **CUDA:** Massively parallel programming using NVIDIA GPUs.

Students must implement the same nonce discovery algorithm in three versions: sequential CPU, OpenMP, and CUDA. They must then evaluate and explain the performance differences.

## 2. Learning Outcomes

Upon completing this assignment, students should be able to:

1. Develop a shared-memory parallel application using OpenMP.
2. Implement a GPU-based parallel application using NVIDIA CUDA.
3. Apply appropriate workload distribution and synchronization techniques.
4. Evaluate the effects of CPU thread count, scheduling, and GPU execution configuration.
5. Compare the scalability, throughput, and overhead of OpenMP and CUDA.
6. Interpret experimental findings using parallel performance metrics.

## 3. Problem Statement

Develop three versions of a simplified blockchain PoW miner:

| Version | Implementation | Computing platform |
|---|---|---|
| A | Sequential C/C++ | Single CPU thread |
| B | Parallel OpenMP | Multicore CPU |
| C | Parallel CUDA | NVIDIA GPU |

All implementations must find the **smallest valid nonce** satisfying:

\[
H = \operatorname{SHA256}(\text{Header} \parallel \text{Nonce})
\]

A nonce is valid when its SHA-256 digest has at least \(D\) **leading zero bits**, where \(D\) is the difficulty.

### Common input specifications

| Parameter | Specification |
|---|---|
| Header | `PDC2026-PARALLEL-MINING` |
| Hash algorithm | SHA-256 |
| Nonce data type | Unsigned 32-bit integer |
| Nonce range | 0 to 4,294,967,295 (inclusive) |
| Nonce encoding | Exactly 8 lowercase hexadecimal ASCII characters |
| Message encoding | ASCII concatenation; no delimiter, null terminator, or newline in the hashed bytes |
| Difficulty levels | 16, 18, 20, and 22 leading zero bits |
| Required result | Smallest valid nonce and corresponding full 64-character SHA-256 digest |

For example, nonce `42` becomes `0000002a`, and the exact bytes hashed are the ASCII characters in:

```text
PDC2026-PARALLEL-MINING0000002a
```

Here, 42 is a **candidate nonce**. To check its encoding, hash the message with no trailing newline:

```sh
printf '%s' 'PDC2026-PARALLEL-MINING0000002a' | openssl dgst -sha256
```

Expected digest: `1a103438655b91251ed84e8ae2bd32b104d6db12b6c6415cb9e59b6c1033eba3`.
Its first hex digit is `1` (binary `0001`), so it has three leading zero bits. Candidate 42 therefore fails all four assigned difficulty levels. Mining means trying candidates until you find the smallest one whose digest passes the chosen difficulty.

The digest is checked in standard SHA-256 byte order, with the first digest byte containing the most significant leading bits. All implementations must use identical message encoding, difficulty checking, and candidate ranges.

### Reading difficulty from a hexadecimal digest

The eight digits in `0000002a` encode the input nonce. To test difficulty, read the **64-digit SHA-256 digest** from the left, keeping its leading zeros. Each hexadecimal digit represents four bits. A hex `0` supplies four zero bits. If two more zero bits are needed, the next digit must be `0`, `1`, `2`, or `3`: their binary forms are `0000`, `0001`, `0010`, and `0011`.

| Difficulty | Required hex prefix | Example that passes |
|---|---|---|
| 16 bits | Four zeros, then any digit | `0000f...` |
| 18 bits | Four zeros, then a digit from 0 to 3 | `00003...` |
| 20 bits | Five zeros, then any digit | `00000f...` |
| 22 bits | Five zeros, then a digit from 0 to 3 | `000003...` |

The dots stand for the remaining digest digits. For example, `00003...` has 18 leading zero bits because its fifth digit, `3`, starts with two zero bits (`0011`). By contrast, `00004...` has only 17 because `4` is `0100`. Both show four leading hex zeros. Extra zeros always qualify because the requirement is **at least** the specified number of bits.

## 4. Assignment Tasks

### Task 1: Sequential CPU Implementation (15 marks)

Implement a baseline in C or C++ that:

1. Generates nonce values in ascending order, starting at zero.
2. Computes SHA-256 for each candidate.
3. Tests whether the digest satisfies the difficulty.
4. Stops at the first valid nonce (which is necessarily the smallest in a sequential ascending search).
5. Reports elapsed time, number of attempted hashes, nonce, digest, and throughput.

Students may use a well-established CPU SHA-256 library, such as OpenSSL.

### Task 2: OpenMP Parallel Implementation (25 marks)

Parallelize the same mining algorithm with OpenMP. The program must:

1. Use `#pragma omp parallel` and a suitable work-sharing technique.
2. Distribute candidate nonces among CPU threads without gaps or duplication within the search range.
3. Handle concurrent discoveries without data races.
4. Return the **smallest** valid nonce, not simply the first value reported by a thread.
5. Support configurable CPU thread counts and report throughput and execution time.

Run the following configurations when supported by the hardware:

| Configuration | OpenMP threads |
|---|---:|
| OMP-1 | 1 |
| OMP-2 | 2 |
| OMP-4 | 4 |
| OMP-8 | 8 |
| OMP-MAX | Maximum available logical CPU threads |

Compare at least these scheduling strategies:

- `schedule(static)`
- `schedule(dynamic)`

Discuss the effects of scheduling and thread count on performance. If a thread count is unsupported or excessive for the available machine, identify that limitation.

### Task 3: CUDA Parallel Implementation (25 marks)

Implement the same algorithm using NVIDIA CUDA. The program must:

1. Perform SHA-256 computation **inside the GPU kernel**.
2. Distribute nonce candidates across GPU threads using a grid-stride loop or equivalent approach.
3. Avoid skipped or duplicated candidates within the assigned search space.
4. Use appropriate atomic operations or another correct synchronization strategy to track candidate results.
5. Establish that the reported nonce is the **smallest** valid nonce.
6. Return the result to the CPU for independent verification.
7. Measure both **kernel-only** and **end-to-end** execution times.

Benchmark these CUDA block sizes:

| Configuration | Threads per block |
|---|---:|
| CUDA-64 | 64 |
| CUDA-128 | 128 |
| CUDA-256 | 256 |
| CUDA-512 | 512 |

Document the grid dimensions used for each configuration.

**Important:** A CUDA kernel that delegates SHA-256 hashing to the CPU does not fulfill this task.

## 5. Comparative Performance Evaluation (20 marks)

### Experiment A: Difficulty versus execution time

Measure mining time for each difficulty level in all three implementations.

| Difficulty | Sequential CPU (ms) | OpenMP (ms) | CUDA (ms) |
|---|---:|---:|---:|
| 16 bits | | | |
| 18 bits | | | |
| 20 bits | | | |
| 22 bits | | | |

Use the best **documented** OpenMP and CUDA configurations for this summary table. Provide separate data for all tested thread counts, scheduling strategies, and CUDA block sizes.

### Experiment B: Parallel speedup

Calculate speedup against the sequential baseline:

\[
S_{\text{OpenMP}} = \frac{T_{\text{Sequential}}}{T_{\text{OpenMP}}}
\]

\[
S_{\text{CUDA}} = \frac{T_{\text{Sequential}}}{T_{\text{CUDA}}}
\]

Plot speedup against difficulty. Use **end-to-end CUDA time** for the primary cross-platform comparison; also report kernel-only measurements separately.

### Experiment C: OpenMP scalability

Measure performance across thread counts and calculate parallel efficiency:

\[
E_{\text{OpenMP}} = \frac{S_{\text{OpenMP}}}{P} \times 100\%
\]

where \(P\) is the number of OpenMP threads. Explain differences between static and dynamic scheduling.

### Experiment D: CUDA configuration

Compare execution time and throughput for 64, 128, 256, and 512 threads per block. Discuss the possible effects of occupancy, register demand, memory access, and kernel-launch overhead.

### Experiment E: Hashing throughput

Compute:

\[
\text{Hash Rate} = \frac{\text{Number of SHA-256 hashes computed}}{\text{Execution time}}
\]

Report results in H/s or MH/s. Distinguish CUDA kernel-only throughput from end-to-end throughput.

### Experiment F: Fixed-workload throughput benchmark (**compulsory**)

In addition to mining mode, implement a **benchmark mode** that hashes every nonce in a fixed candidate range, **without stopping when a valid nonce is discovered**.

Use these candidate counts, starting at nonce zero:

| Benchmark | Number of candidates |
|---|---:|
| FW-18 | \(2^{18}\) = 262,144 |
| FW-20 | \(2^{20}\) = 1,048,576 |
| FW-22 | \(2^{22}\) = 4,194,304 |
| FW-24 | \(2^{24}\) = 16,777,216 |

All implementations must hash each candidate in the specified range **exactly once**. Report wall-clock time and throughput. For a correctness check, record the smallest valid nonce found within the range (if one exists) and validate it against the sequential reference. Benchmark timing must include the full hash evaluation workload, not just the search for a hit.

**Why this matters:** Different parallel implementations may examine different numbers of candidates before a mining-mode search can safely terminate. Fixed-workload benchmarking enables a fairer comparison because the hash count is identical.

### Experimental fairness requirements

- All versions must produce the same smallest valid nonce for each difficulty in mining mode.
- All versions must use the same encoded message, SHA-256 digest rules, and nonce domain.
- Repeat each timed experiment at least **five times**; report mean and standard deviation.
- Document CPU and GPU models, thread/core counts, CUDA version, compiler versions, optimization flags, and libraries.
- Exclude compilation from timing.
- Use a suitable monotonic high-resolution clock for CPU elapsed times.
- Use CUDA events for kernel-only times and a host-side clock for end-to-end times, with correct synchronization.
- Compare **end-to-end** runtime when claiming overall OpenMP-versus-CUDA speedup.
- Note any differences in SHA-256 library or implementation optimization when interpreting results.

## 6. Parallel Execution Architecture

```text
                    COMMON INPUT
             Header + Difficulty + Range
                           |
             +-------------+-------------+
             |             |             |
        Sequential       OpenMP         CUDA
         1 CPU thread   CPU thread pool  GPU thread grid
             |             |             |
        SHA-256 per     SHA-256 per     SHA-256 per
          nonce          nonce           nonce
             |             |             |
             +-------------+-------------+
                           |
                   Verify correctness
                           |
                   Compare runtimes,
                 speedup, and throughput
```

All implementations must follow the same input encoding and validity test. Appropriate synchronization is required when multiple threads discover valid candidates.

## 7. Discussion and Critical Analysis (10 marks)

Address all questions in the technical report:

1. Why is nonce discovery well suited to both OpenMP and CUDA?
2. How do the two programming models differ in memory organization and task execution?
3. Why does increasing the number of OpenMP threads not always produce linear speedup?
4. How do OpenMP scheduling strategies affect workload distribution and execution time?
5. When might OpenMP outperform CUDA, despite CUDA supporting far more parallel threads?
6. What problems arise when multiple threads discover valid nonces simultaneously?
7. Which platform performs best in **mining mode**, and which achieves the highest **fixed-workload hash throughput**? Explain any differences.

## 8. Assessment Rubric

| Component | Marks |
|---|---:|
| Sequential CPU implementation | 15 |
| OpenMP implementation and synchronization | 25 |
| CUDA implementation and synchronization | 25 |
| Experimental benchmarking and comparison | 20 |
| Critical analysis and discussion | 10 |
| Report quality and reproducibility | 5 |
| **Total** | **100** |

## 9. Submission Requirements

Submit a single ZIP archive with the following organization:

```text
PDC_Assignment_StudentID/
├── sequential/
│   └── mining_cpu.cpp
├── openmp/
│   └── mining_openmp.cpp
├── cuda/
│   └── mining_cuda.cu
├── results/
│   ├── benchmark.csv
│   └── graphs/
├── report.pdf
└── README.md
└── AI_reference.md
```

The **6–10 page report** must include algorithm descriptions, experimental design, hardware specifications, benchmark tables and graphs, critical analysis, and a conclusion.

The README must explain how to compile and execute all implementations, including how to select mining or fixed-workload benchmark mode and how to configure OpenMP threads/CUDA block sizes.

Illustrative compilation commands (adjust paths and dependencies as needed):

```bash
# Sequential (OpenSSL)
g++ -O3 mining_cpu.cpp -lcrypto -o mining_cpu

# OpenMP (OpenSSL)
g++ -O3 -fopenmp mining_openmp.cpp -lcrypto -o mining_openmp

# CUDA (GPU-side SHA-256 implementation)
nvcc -O3 mining_cuda.cu -o mining_cuda
```

**Hardware access:** CUDA measurements require an NVIDIA GPU compatible with the installed CUDA toolkit. Students without one should arrange access to a university GPU machine or a suitable remote/cloud environment and disclose the execution hardware.

## 10. AI reference

If you use AI to help you code, include the AI_reference.md file. This include the type of AI being used and prompts being used to help you code.

