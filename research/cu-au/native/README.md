# Native code used by the particle worker

The 12 files in `icdr/` and `performance/` are byte-for-byte copies of the project sources identified in the Pyneral 7.1.0.dev0 build record. `identity.json` lists those SHA-256 values, the serial PhreeqcRM source archive identity, the Windows runtime identities and recorded compile settings. The outer CMake driver, this README and the verification script were prepared for this study. This deposit was checked against the local build inputs and runtime files. No new binary was compiled or tested here.

## Dependencies and scientific scope

* `icdr.dll` supplies the spherical finite-volume transport kernel used by the Python worker. The shared target contains geometry, transport and thermodynamic helper sources. Including a temperature helper in the library does not mean the experiment used a Pitzer activity model. Aqueous speciation and phase reactions used PhreeqcRM, the specified Thermoddem file and the aqueous acetate extension in the candidate `particle/model/chemistry.py`.
* `selected_output_bridge.dll` copies numeric selected-output fields from the existing IPhreeqc instance. It resolves the API dynamically in the loaded engine. `rm_cell_checkpoint.dll` saves and restores a quiescent cell workspace. `rm_basis_order.dll` handles the order of existing secondary masters during restoration. The last two are tied to the exact serial x64 PhreeqcRM C++ ABI. The worker checks all runtime file identities at startup even when a particular restoration path is unused.
* The external engine is the USGS `phreeqc-dev/phreeqcrm` release v3.8.6. The recorded source file is `phreeqcrm-v3.8.6.tar.gz`. The engine archive, headers, libraries, DLLs and vendor databases are absent from this directory. The runtime's `LICENSE` identifies the PhreeqcRM distribution as CC0 1.0. The reference database header identifies the BRGM Thermoddem PHREEQC export V1.10 of 15 December 2020. No separate grant for redistributing this database was found in that file. Supply an independently authorized copy and compare the complete file digest. The database and the LLNL-derived acetate parameters have separate provenance from the PhreeqcRM software license.
* Recorded dependencies include the MSVC and Universal C runtimes, the Microsoft OpenMP runtime for PhreeqcRM, and a one-thread serial worker. The verified chemical backend did not use an MPI build. A standalone PHREEQC executable is unnecessary for the recorded worker. Replotting and reading the supplied tables do not require DLLs.

## Identity checks

Run `python -B verify.py` from this directory with Python 3.11 or later. Optional arguments `--runtime` and `--rm-archive` accept the original local runtime directory and the original source archive. The checks compare bytes without executing user-supplied libraries. The runtime directory must include the exact `manifest.json` and its eight files, including the accompanying README and LICENSE. The candidate also checks runtime and checkpoint identities in Python. Independently rebuilt files may have different hashes even with similar numerical behavior. A rebuild alone cannot certify equivalence or resume the reference checkpoints.

## Rebuild instructions for a separate evaluation

Use separate, empty build directories and an x64 MSVC developer shell. The recorded compiler family was Visual Studio 18 Insiders with MSVC 14.52. The shared transport target used C++14 and Release flags `/MD /O2 /Ob2 /DNDEBUG`. The outer driver calls the recorded ICDR subdirectory directly because the larger application's unrelated PHREEQC and host targets are outside this study.

```text
cmake -S native -B build-transport -G "Visual Studio 18 2026" -A x64
cmake --build build-transport --config Release --target icdr icdr_selftest
```

For a separate bridge build, extract the matching upstream source in `rm-source`. Its CMake configuration generates `irm_dll_export.h` in `build-rm`. Provide the matching import library. Adjust paths to match the local toolchain and the actual location of the generated import library.

```text
cmake -S rm-source -B build-rm -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DPHREEQCRM_BUILD_MPI=OFF -DPHREEQCRM_DISABLE_OPENMP=OFF -DPHREEQCRM_BUILD_PYTHON=OFF -DPHREEQCRM_WITH_YAML_CPP=OFF -DPHREEQCRM_USE_ZLIB=OFF
cmake --build build-rm --target PhreeqcRM
cmake -S native -B build-bridges -G Ninja -DCMAKE_BUILD_TYPE=Release -DPYNERAL_RM_BRIDGES=ON -DRM_SOURCE_DIR:PATH=rm-source -DRM_BINARY_DIR:PATH=build-rm -DRM_IMPORT_LIBRARY:FILEPATH=build-rm/PhreeqcRM.lib
cmake --build build-bridges --target selected_output_bridge rm_cell_checkpoint rm_basis_order
```

The new driver follows the recorded C++17, OpenMP and allocation definitions for the two workspace libraries. These commands are supplied for independent inspection. The bridge bindings depend on exported C++ symbols, object layout and compiler settings. Before using any new build for research, establish its identity independently and test transport, rollback, conservation, saved-state compatibility and paired scientific trajectories in isolation. Keep the archived runtime unchanged.
