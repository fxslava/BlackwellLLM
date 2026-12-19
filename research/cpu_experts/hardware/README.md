# Ryzen 5 7500F audit

Run from the Engine worktree in an x64 Visual Studio developer PowerShell.

```powershell
Get-CimInstance Win32_PhysicalMemory | Format-Table BankLabel,DeviceLocator,Capacity,ConfiguredClockSpeed,PartNumber
Get-CimInstance Win32_Processor | Format-List Name,MaxClockSpeed
New-Item -ItemType Directory -Force out/cpu-hardware
Push-Location out/cpu-hardware
cl /O2 /EHsc /std:c++20 ../../research/cpu_experts/hardware/probe.cpp pdh.lib
.\probe.exe
Pop-Location
```

This standalone diagnostic targets one Windows x64 processor group. It leaves no workers running and modifies no affinity outside the test threads.

## Capabilities

The [AMD specifications](https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-5-7500f.html) identify Raphael Zen 4, dual DDR5 channels. CIM showed four 16 GiB AD5U480016G-B DIMMs distributed A1/A2/B1/B2, configured speed 3600. The installed part number alone would overstate configured speed.

Local CPUID signature 00a60f12, leaf 7.0 registers 00000001 f1bf93a9 00405fc6 00000010, 7.1 EAX 00000020. XSAVE, OSXSAVE, AVX, F16C, FMA, AVX2 present. XCR0=E7 enables XMM/YMM, opmask and ZMM. AVX512F, DQ, CD, BW, VL, VBMI, VBMI2, VNNI and BF16 present. AVX-VNNI, AVX512FP16 and AMX_TILE absent. AVX512-VNNI does not imply AVX-VNNI.

Windows core masks 003, 00c, 030, 0c0, 300, c00 have the same efficiency class. Each pair of SMT siblings shares 32 KiB L1D, 32 KiB L1I and 1 MiB L2. All twelve threads share a 32 MiB L3 (fff). Cache lines are 64 bytes.

The default VS 2022 vcvars64 toolchain (MSVC 19.34.31948) compiled explicit YMM and ZMM FMA intrinsics at baseline flags, checked by disassembly. Keep detection and scalar functions at baseline. Require OSXSAVE before XGETBV, AVX/FMA/AVX2 and XCR0 mask 06 before YMM kernels. Require XCR0 mask E6 and all emitted AVX512 features before ZMM code. With [MSVC /arch](https://learn.microsoft.com/en-us/cpp/build/reference/arch-x64?view=msvc-170), account for possible BMI instructions and the F/CD/BW/DQ/VL feature bundle. Never enable advanced ISA for the entire project. Verify generated code after optimization.

## Measured host envelope

Pinned one thread per physical core starting at LP0, even IDs. Nine consecutive reads of 384 MiB across disjoint ranges using four AVX packed float sums. Timed wall interval includes two barriers. Decimal GB/s of useful bytes.

| Workers | Min | Median | Max |
|---:|---:|---:|---:|
|1|35.03|41.53|43.37|
|2|32.94|46.02|47.09|
|4|34.05|45.62|46.91|
|5|22.21|44.31|46.97|
|6|38.43|43.89|45.47|

Windows PDH CPU0 percent processor performance, five 1 s intervals during repeated explicit FMA. Estimated GHz uses median percentage times nominal 3.701 GHz.

| Workers | FMA width | Samples (%) | Approx. GHz |
|---:|---:|---|---:|
|1|256|135.9 136.0 135.9 136.0 136.0|5.03|
|1|512|136.0 136.0 132.3 131.1 132.4|4.90|
|5|256|130.5 131.7 132.2 131.1 131.2|4.86|
|5|512|131.2 131.6 131.9 131.6 131.6|4.87|

These short synthetic runs on a shared machine cannot establish thermal equilibrium or attribute a single-core clock change to vector width. The five-worker frequencies were close. Compare both widths on real weights. Favor contiguous output rows and register-resident decode tables. Test 1/2/4/5 workers with a core left free for GPU work, 6 as a diagnostic. Two workers reach the best stream median here, though compute-heavy kernels could scale further. Measure DMA overlap separately.
