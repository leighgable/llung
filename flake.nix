{
  description = "uv2nix and rust for a chat/harness";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    llama-cpp = {
      url = "github:ggml-org/llama.cpp";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    prefix-src = {
      url = "github:leighgable/prefix";
      flake = false;
    };

    boundless-src = {
      url = "github:kensho-technologies/fastboundlessbpe";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
      rust-overlay,
      llama-cpp,
      prefix-src,
      boundless-src,
      ...
    }:
    let
      inherit (nixpkgs) lib;
      forAllSystems = lib.genAttrs lib.systems.flakeExposed;

      # GPU backend: "rocm" (AMD) or "cpu" (portable — e.g. an old Intel
      # ThinkPad). Pure eval can't probe hardware, so packages take an
      # explicit `backend` arg (see the *-cpu outputs). devShells run
      # under impure eval (`nix develop`, direnv): LLUNG_GPU wins, else
      # the amdgpu driver's presence decides. Under pure eval both
      # probes are empty/false → "cpu".
      gpuBackendFor =
        system:
        let
          override = builtins.getEnv "LLUNG_GPU";
        in
        if override != "" then
          override
        else if lib.hasSuffix "linux" system && builtins.pathExists "/sys/module/amdgpu" then
          "rocm"
        else
          "cpu";

      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };

      overlay = workspace.mkPyprojectOverlay {
        sourcePreference = "wheel";
      };

      editableOverlay = workspace.mkEditablePyprojectOverlay {
        root = "$REPO_ROOT";
      };

      # Unfree package names torch-bin / triton-bin / torchvision-bin pull
      # in on the pinned nixpkgs (found by evaluating with a tracing
      # allowUnfree predicate). Scoped to the CUDA nixpkgs instance ONLY
      # (below), so the app / cpu / rocm closures can never acquire an
      # unfree dep by accident. A nixpkgs bump that adds a new one fails
      # eval loudly, naming the package.
      cudaUnfree = [
        "torch"
        "triton"
        "torchvision"
        "cccl"
        "cudnn"
        "cuda_compat"
        "cuda_crt"
        "cuda_cudart"
        "cuda_cupti"
        "cuda_nvcc"
        "cuda_nvml_dev"
        "cuda_nvrtc"
        "cuda_profiler_api"
        "libcublas"
        "libcudla"
        "libcufft"
        "libcufile"
        "libcusolver"
        "libcusparse"
        "libcusparse_lt"
        "libnvfatbin"
        "libnvjitlink"
        "libnvshmem"
        "libnvvm"
      ];

      # backend: "rocm" → nixpkgs' ROCm torch; "cpu" → plain CPU torch
      # (Intel / old GPUs: no ROCm stack in the closure); "cuda" →
      # nixpkgs' prebuilt torch-bin wheel + matching triton-bin /
      # torchvision-bin (cloud NVIDIA; container input only, see phase 4b).
      mkPythonSets =
        system: backend:
        assert lib.assertOneOf "backend" backend [
          "cpu"
          "rocm"
          "cuda"
        ];
        let
          isCuda = backend == "cuda";
          pkgs = import nixpkgs (
            {
              inherit system;
              overlays = [ rust-overlay.overlays.default ];
            }
            # Only the CUDA instance is unfree-enabled; cpu/rocm import
            # with NO config attr at all, so their derivation hashes are
            # byte-for-byte what they were before phase 4b.
            // lib.optionalAttrs isCuda {
              config.allowUnfreePredicate = drv: lib.elem (lib.getName drv) cudaUnfree;
            }
          );
          python = pkgs.python314;
          hacks = pkgs.callPackage pyproject-nix.build.hacks { };

          torchFrom =
            if backend == "rocm" then
              python.pkgs.torchWithRocm
            else if isCuda then
              python.pkgs.torch-bin
            else
              python.pkgs.torch;

          # cpu/rocm: drop every NVIDIA wheel (nvidia-*, cuda-*). cuda:
          # still drop the PyPI nvidia-* / cuda-toolkit library wheels
          # (torch-bin RPATHs nixpkgs cudaPackages instead) but KEEP
          # cuda-bindings (+ cuda-pathfinder) from uv.lock — torch-bin
          # lists it as a runtime dependency.
          dropNvidia =
            name:
            lib.hasPrefix "nvidia-" name
            || (if isCuda then name == "cuda-toolkit" else lib.hasPrefix "cuda-" name);
          stripDeps =
            old:
            (old.passthru or { })
            // {
              dependencies = lib.filterAttrs (n: _: !dropNvidia n) (old.passthru.dependencies or { });
            };

          projectOverlay =
            final: prev:
            {
              # Not in uv.lock: uv2nix cannot read a path dependency outside
              # this flake, so it is built here from the prefix-src input.
              # Runtime deps are listed by hand: torch + triton (kernels),
              # transformers (prefix.modeling; pinned in ./pyproject.toml).
              # prefix's own pyproject also lists accelerate / ipython /
              # pytest, which the kernels never import.
              prefix = final.stdenv.mkDerivation {
                pname = "prefix";
                version = "0.1.0";
                src = prefix-src;
                nativeBuildInputs = [ final.pyprojectHook ] ++ final.resolveBuildSystem { uv-build = [ ]; };
                passthru.dependencies = {
                  torch = [ ];
                  triton = [ ];
                  transformers = [ ];
                };
              };
              heapdict = hacks.nixpkgsPrebuilt {
                from = python.pkgs.heapdict;
              };

              boundlessbpe =
                let
                  rustPlatform = pkgs.rustPlatform;
                in
                final.stdenv.mkDerivation {
                  pname = "boundlessbpe";
                  version = "0.1.0";
                  src = boundless-src;

                  env.PYO3_USE_ABI3_FORWARD_COMPATIBILITY = "1";

                  cargoDeps = rustPlatform.importCargoLock {
                    lockFile = "${boundless-src}/Cargo.lock";
                  };

                  nativeBuildInputs = [
                    final.pyprojectHook
                    rustPlatform.cargoSetupHook
                    rustPlatform.maturinBuildHook
                  ]
                  ++ final.resolveBuildSystem { maturin = [ ]; };

                  passthru.dependencies = {
                    regex = [ ];
                    heapdict = [ ];
                  };
                };

              torch =
                # No derivation input: a nixpkgs bump that moves torch off
                # 2.15.0 (the uv.lock pin triton/transformers resolve
                # against) fails loudly instead of silently mixing ABIs.
                assert lib.assertMsg (
                  torchFrom.version == prev.torch.version
                ) "nixpkgs torch ${torchFrom.version} != uv.lock torch ${prev.torch.version} (${backend})";
                (hacks.nixpkgsPrebuilt {
                  from = torchFrom;
                  prev = prev.torch;
                }).overrideAttrs
                  (old: {
                    passthru = stripDeps old;
                  });
              torchvision =
                # cuda: the prebuilt torchvision-bin, linked against
                # torch-bin. cpu/rocm: unchanged from before phase 4b
                # (note R2: this links nixpkgs' CPU torch and passes
                # prev.torch — a pre-existing quirk, fixed in its own
                # commit, kept here so hashes stay identical).
                if isCuda then
                  (hacks.nixpkgsPrebuilt {
                    from = python.pkgs.torchvision-bin;
                    prev = prev.torchvision;
                  }).overrideAttrs
                    (old: {
                      passthru = stripDeps old;
                    })
                else
                  (hacks.nixpkgsPrebuilt {
                    from = python.pkgs.torchvision;
                    prev = prev.torch;
                  }).overrideAttrs
                    (old: {
                      passthru = (old.passthru or { }) // {
                        dependencies = lib.filterAttrs (
                          name: _: !(lib.hasPrefix "nvidia-" name || lib.hasPrefix "cuda-" name)
                        ) (old.passthru.dependencies or { });
                      };
                    });
            }
            // lib.optionalAttrs isCuda {
              # nixpkgs' triton-bin (= uv.lock 3.9.0) symlinks nixpkgs'
              # ptxas and falls back to /run/opengl-driver/lib for libcuda;
              # the PyPI wheel instead shells out to `ldconfig -p`, which a
              # Nix image does not have.
              triton = hacks.nixpkgsPrebuilt {
                from = python.pkgs.triton-bin;
                prev = prev.triton;
              };
            };
        in
        (pkgs.callPackage pyproject-nix.build.packages {
          inherit python;
        }).overrideScope
          (
            lib.composeManyExtensions [
              pyproject-build-systems.overlays.wheel
              overlay
              projectOverlay
            ]
          );

      # The ROCm set: existing outputs (python-env, research) keep it.
      pythonSets = forAllSystems (system: mkPythonSets system "rocm");

      # the genesis world interpreter.
      simWorkspace = uv2nix.lib.workspace.loadWorkspace {
        workspaceRoot = ./sim-tool;
      };

      simNativeLibs =
        pkgs: with pkgs; [
          libGL
          libglvnd
          libGLU
          mesa
          vulkan-loader
          libX11
          libxext
          libxrender
          libxi
          libxcursor
          libxrandr
          libxinerama
          libxxf86vm
          wayland
          libxkbcommon
          zlib
          stdenv.cc.cc.lib
        ];

      simPythonSets = forAllSystems (
        system:
        let
          inherit (sharedFor system) pkgs;
          python = pkgs.python314;
          hacks = pkgs.callPackage pyproject-nix.build.hacks { };
          backend = gpuBackendFor system;

          torchFrom = if backend == "rocm" then python.pkgs.torchWithRocm else python.pkgs.torch;

          simFixups =
            final: prev:
            let
              addSimLibs =
                pkg:
                pkg.overrideAttrs (old: {
                  buildInputs =
                    (old.buildInputs or [ ])
                    ++ simNativeLibs pkgs
                    ++ [
                      pkgs.zlib
                      pkgs.glfw
                      pkgs.libgcc.lib
                    ];
                  autoPatchelfIgnoreMissingDeps = [
                    "libcuda.so.1"
                    "libnvidia-ml.so.1"
                    "libamdhip64.so"
                    "libnvrtc.so.12"
                    "libnvJitLink.so.12"
                  ];
                });
            in
            {
              torch =
                (hacks.nixpkgsPrebuilt {
                  from = python.pkgs.torch;
                  prev = prev.torch;
                }).overrideAttrs
                  (old: {
                    passthru = (old.passthru or { }) // {
                      dependencies = lib.filterAttrs (
                        name: _: !(lib.hasPrefix "nvidia-" name || lib.hasPrefix "cuda-" name)
                      ) (old.passthru.dependencies or { });
                    };
                  });

              genesis-world = addSimLibs prev.genesis-world;
            }
            // lib.optionalAttrs (prev ? libigl) {
              # patchelf 0.15.2 corrupts igl/pyigl_core.abi3.so: its DT_INIT stub
              # shares the header page of the RX segment, and --set-rpath clobbers
              # it with padding → segfault at dlopen. Ship the wheel unpatched;
              # libstdc++ resolves via LD_LIBRARY_PATH in the sim-python wrapper.
              libigl = prev.libigl.overrideAttrs (old: {
                dontAutoPatchelf = true;
              });
            }
            // lib.optionalAttrs (prev ? mujoco-core) {
              mujoco-core = addSimLibs prev.mujoco-core;
            }
            // lib.optionalAttrs (prev ? mujoco-studio) {
              mujoco-studio = (addSimLibs prev.mujoco-studio).overrideAttrs (old: {
                buildInputs = (old.buildInputs or [ ]) ++ lib.optional (final ? mujoco-core) final.mujoco-core;
                postFixup =
                  (old.postFixup or "")
                  + lib.optionalString (final ? mujoco-core) ''
                    addAutoPatchelfSearchPath "${final.mujoco-core}/${python.sitePackages}/mujoco"
                  '';
              });
            }
            // lib.optionalAttrs (prev ? numba) {
              numba = prev.numba.overrideAttrs (old: {
                buildInputs = (old.buildInputs or [ ]) ++ [
                  pkgs.tbb
                  pkgs.libgcc.lib
                ];
              });
            }
            // lib.optionalAttrs (prev ? gs-madrona) {
              gs-madrona = addSimLibs prev.gs-madrona;
            }
            // lib.optionalAttrs (prev ? pymeshlab) {
              pymeshlab = (addSimLibs prev.pymeshlab).overrideAttrs (old: {
                buildInputs = (old.buildInputs or [ ]) ++ [
                  pkgs.e2fsprogs
                  pkgs.p11-kit
                  pkgs.gmp
                  pkgs.fontconfig
                  pkgs.freetype
                  pkgs.libgpg-error
                ];
              });
            };
        in
        (pkgs.callPackage pyproject-nix.build.packages {
          inherit python;
        }).overrideScope
          (
            lib.composeManyExtensions [
              pyproject-build-systems.overlays.wheel
              (simWorkspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
              simFixups
            ]
          )
      );

      simFor =
        system:
        let
          inherit (sharedFor system) pkgs;
          env = simPythonSets.${system}.mkVirtualEnv "llung-sim-env" simWorkspace.deps.default;
          libPath = pkgs.lib.makeLibraryPath (
            simNativeLibs pkgs
            ++ [
              pkgs.stdenv.cc.cc.lib
              pkgs.libgcc.lib
              pkgs.zlib
              pkgs.glfw
            ]
          );
        in
        pkgs.runCommand "sim-interp" { passthru = { inherit env; }; } ''
          mkdir -p $out/bin
          cat > $out/bin/sim-python <<EOF
          #!${pkgs.runtimeShell}
          export LD_LIBRARY_PATH="${libPath}\''${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
          exec ${env}/bin/python3 "\$@"
          EOF
          chmod +x $out/bin/sim-python
        '';

      # The cad tool's interpreter: build123d (B-rep CAD on OpenCascade),
      # manifold3d + trimesh (mesh booleans for existing STLs) and the
      # llung_cad helpers. Its OWN uv project (./cad-tool, own uv.lock):
      # build123d pins numpy/scipy/sympy ranges that must never constrain
      # the trainer env, and OCP (OpenCascade bindings) exists only as
      # PyPI wheels, so it can't join the nixpkgs-only python_tool.
      #   cd cad-tool && uv lock    # after editing its pyproject.toml
      cadWorkspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./cad-tool; };

      cadPythonSets = forAllSystems (
        system:
        let
          inherit (sharedFor system) pkgs;
          python = pkgs.python314;
          # manylinux wheels are autoPatchelf'ed; these are the system
          # libraries they expect but don't bundle.
          cadFixups = final: prev: {
            cadquery-ocp-novtk = prev.cadquery-ocp-novtk.overrideAttrs (old: {
              buildInputs = (old.buildInputs or [ ]) ++ cadNativeLibs pkgs;
            });
          };
        in
        (pkgs.callPackage pyproject-nix.build.packages {
          inherit python;
        }).overrideScope
          (
            lib.composeManyExtensions [
              pyproject-build-systems.overlays.wheel
              (cadWorkspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
              cadFixups
            ]
          )
      );

      # Libraries OpenCascade's wheel links against (OpenGL/X11 for its
      # visualization toolkits — loaded at import even when unused).
      cadNativeLibs =
        pkgs: with pkgs; [
          libGL
          libGLU
          libx11
          libxext
          libxrender
          libxi
          libxcursor
          libxrandr
          libxinerama
          libxft
          fontconfig
          freetype
          expat
          zlib
          stdenv.cc.cc.lib
        ];

      # `cad-python`: a distinct binary name, like torch-python — the
      # repl resolves interpreters by name from PATH and `python3` must
      # keep meaning the lean python_tool. (A symlink, not a wrapper
      # script: the venv finds its pyvenv.cfg via argv[0].)
      cadFor =
        system:
        let
          inherit (sharedFor system) pkgs;
          env = cadPythonSets.${system}.mkVirtualEnv "llung-cad-env" cadWorkspace.deps.default;
        in
        pkgs.runCommand "cad-interp" { passthru = { inherit env; }; } ''
          mkdir -p $out/bin
          ln -s ${env}/bin/python3 $out/bin/cad-python
        '';

      # Shared per-system pieces: the devShell and the packaged app use
      # the SAME nixpkgs, Rust toolchain and repl python closure.
      sharedFor =
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ rust-overlay.overlays.default ];
          };
          # Python for the agent's repl tool, defined with pyproject-nix:
          # a real pyproject.toml (./python-tool) rendered into a
          # withPackages closure, so adding deps is a pyproject edit.
          # boundlessbpe is a Rust/maturin build from the boundless-src
          # flake input (not a PyPI wheel), so it enters the nixpkgs
          # package set via packageOverrides; pyproject-nix then resolves
          # the pyproject dep against it like any other.
          pythonTool = pkgs.python314.override {
            packageOverrides = final: prev: {
              boundlessbpe = prev.buildPythonPackage {
                pname = "boundlessbpe";
                version = "0.1.0";
                src = boundless-src;
                pyproject = true;
                cargoDeps = pkgs.rustPlatform.importCargoLock {
                  lockFile = "${boundless-src}/Cargo.lock";
                };
                nativeBuildInputs = [
                  pkgs.rustPlatform.cargoSetupHook
                  pkgs.rustPlatform.maturinBuildHook
                ];
                propagatedBuildInputs = [
                  final.regex
                  final.heapdict
                ];
                env.PYO3_USE_ABI3_FORWARD_COMPATIBILITY = "1";
                doCheck = false;
              };
            };
          };
          pythonToolProject = pyproject-nix.lib.project.loadPyproject {
            projectRoot = ./python-tool;
          };
        in
        {
          inherit pkgs;
          rustToolchain = pkgs.rust-bin.selectLatestNightlyWith (
            toolchain:
            toolchain.default.override {
              extensions = [
                "rust-src"
                "rustfmt"
                "clippy"
              ];
              # Apple targets for the llung-ffi XCFramework / LlungKit
              # (plan B3: scripts/build-xcframework.sh). Darwin only —
              # Xcode and xcodebuild deliberately stay outside Nix.
              targets = lib.optionals pkgs.stdenv.hostPlatform.isDarwin [
                "aarch64-apple-darwin"
                "x86_64-apple-darwin"
                "aarch64-apple-ios"
                "aarch64-apple-ios-sim"
              ];
            }
          );
          python_tool = pythonTool.withPackages (
            pythonToolProject.renderers.withPackages {
              python = pythonTool;
            }
          );
        };

      # Research harness pieces (Linux; ROCm or CPU torch). Nix is lazy: nothing
      # here — torch, ROCm, triton, prefix — is evaluated or fetched
      # unless a research output (llung-research, the research devShell,
      # torch-python) is actually built.
      researchFor =
        system: backend:
        let
          inherit (sharedFor system) pkgs;
          # Phase 0 research harness: the torch trainer interpreter.
          # The SAME uv2nix package set as the dev virtualenv (torch
          # with the ROCm nixpkgs build via hacks.nixpkgsPrebuilt,
          # tensorboard, tbparse, pyyaml, numpy — see ./pyproject.toml),
          # rendered as its own non-editable env so experiments get the
          # installed packages. The wrapper's only job is a distinct
          # binary name: repl deps resolve interpreters by name from
          # PATH, and `python3` must keep meaning the lean python_tool
          # closure. (A symlink, not a makeWrapper script: the venv
          # finds its pyvenv.cfg via argv[0].)
          python_torch = (mkPythonSets system backend).mkVirtualEnv "llung-torch-env" (
            workspace.deps.default
            // {
              prefix = [ ];
              boundlessbpe = [ ];
            }
          );
        in
        {
          inherit python_torch;
          torch-interp = pkgs.runCommand "torch-interp" { } ''
            mkdir -p $out/bin
            ln -s ${python_torch}/bin/python3 $out/bin/torch-python
          '';
          # gfx1150 iGPU; ROCm needs the override to pick its kernels.
          # Only used when backend == "rocm".
          gfxVersion = "11.5.0";
        };

      # Rust sources: only what cargo needs, so target/, logs and the
      # python/nix side stay out of the source hash.
      llungSrc = lib.fileset.toSource {
        root = ./llung;
        fileset = lib.fileset.unions [
          ./llung/Cargo.toml
          ./llung/Cargo.lock
          ./llung/crates
          ./llung/runtime-tools
        ];
      };

      # The pdf_read / pdf_view helper: PDF -> Markdown (pdf-inspector,
      # native text only — no OCR) and page images (hayro). Pure Rust: a
      # self-contained binary needing only libc, so the bubblewrap
      # sandbox binds a tiny closure and nothing loads at run time.
      llungPdfFor =
        system:
        let
          inherit (sharedFor system) pkgs rustToolchain;
          rustPlatform = pkgs.makeRustPlatform {
            cargo = rustToolchain;
            rustc = rustToolchain;
          };
        in
        rustPlatform.buildRustPackage {
          pname = "llung-pdf";
          version = "0.1.0";
          src = llungSrc;
          cargoLock.lockFile = ./llung/Cargo.lock;
          cargoBuildFlags = [
            "-p"
            "llung-pdf"
          ];
          doCheck = false;
          nativeBuildInputs = [ pkgs.removeReferencesTo ];
          # Panic locations embed std's source path, which drags the
          # whole toolchain (~1.6 GB, docs included) into the closure.
          postInstall = ''
            remove-references-to -t ${rustToolchain} $out/bin/llung-pdf
          '';
          meta = {
            description = "PDF text and page images for llung's pdf_read / pdf_view tools";
            mainProgram = "llung-pdf";
          };
        };

      # Standalone p2p relay server: pure Rust (or add buildInputs if it
      # links sqlite/zstd), stripped of toolchain references so the closure
      # stays small on a remote VPS.
      llungRelayFor =
        system:
        let
          inherit (sharedFor system) pkgs;
          minimalToolchain = pkgs.rust-bin.selectLatestNightlyWith (toolchain: toolchain.minimal);
          rustPlatform = pkgs.makeRustPlatform {
            cargo = minimalToolchain;
            rustc = minimalToolchain;
          };
        in
        rustPlatform.buildRustPackage {
          pname = "llung-relay";
          version = "0.1.0";
          src = llungSrc;
          cargoLock.lockFile = ./llung/Cargo.lock;
          # Replace "relay" with the exact package name in llung/crates/<relay>/Cargo.toml
          cargoBuildFlags = [
            "-p"
            "relay"
          ];
          # Prevent rustc from spawning multiple heavy LLVM codegen threads in parallel
          enableParallelBuilding = false;
          CARGO_BUILD_JOBS = "1";
          CARGO_PROFILE_RELEASE_LTO = "off";
          CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16";
          doCheck = false;
          nativeBuildInputs = [
            pkgs.pkg-config
            pkgs.removeReferencesTo
          ];
          buildInputs = [
            pkgs.sqlite
          ];
          # Uncomment if the relay crate links sqlite or zstd:
          # nativeBuildInputs = [ pkgs.pkg-config pkgs.removeReferencesTo ];
          # buildInputs = [ pkgs.sqlite pkgs.zstd ];
          postInstall = ''
            remove-references-to -t ${minimalToolchain} $out/bin/*
          '';
          meta = {
            description = "llung p2p relay server";
            mainProgram = "llung-relay"; # Match the [[bin]] name in Cargo.toml
            platforms = lib.platforms.linux;
          };
        };

      # The Rust app, unwrapped: built ONCE and shared by every variant
      # (lean, research, later app bundles), so switching variants never
      # recompiles.
      llungUnwrappedFor =
        system:
        let
          inherit (sharedFor system) pkgs rustToolchain;
          inherit (pkgs) lib;
          rustPlatform = pkgs.makeRustPlatform {
            cargo = rustToolchain;
            rustc = rustToolchain;
          };
        in
        rustPlatform.buildRustPackage {
          pname = "llung-unwrapped";
          version = "0.1.0";
          src = llungSrc;
          cargoLock.lockFile = ./llung/Cargo.lock;
          cargoBuildFlags = [
            "-p"
            "tui"
            # The headless host frontend (plan C5): `llung-cli --headless`
            # serves the same account/agents without a terminal.
            "-p"
            "cli"
          ];
          # The suites need bubblewrap, a user systemd, network stubs and
          # model servers; they run in the devShell (`cargo test`).
          doCheck = false;
          nativeBuildInputs = [
            pkgs.pkg-config
            pkgs.removeReferencesTo
          ];
          # nixpkgs' cargo setup hook un-vendors C libraries on purpose
          # (LIBSQLITE3_SYS_USE_PKG_CONFIG=1, ZSTD_SYS_USE_PKG_CONFIG=1):
          # link nixpkgs' sqlite and zstd, so their security updates flow
          # through nixpkgs. Plain `cargo build` still uses rusqlite's
          # bundled sqlite.
          buildInputs = [
            pkgs.sqlite
            pkgs.zstd
          ];
          postInstall = ''
            # wasm tools next to the binary, where agent::paths finds them
            # (<exe dir>/../share/llung/runtime-tools) — the same
            # exe-relative lookup an app bundle uses on macOS/iOS.
            # current_exe() resolves symlinks, so the wrapped variants
            # below still find them here.
            mkdir -p $out/share/llung
            cp -r runtime-tools $out/share/llung/
            # std source paths in panic messages would otherwise keep the
            # whole Rust toolchain (~1.6 GB) in the app's closure.
            remove-references-to -t ${rustToolchain} $out/bin/*
          '';
          meta = {
            description = "llung: p2p chat with local, sandboxed agents (unwrapped binary)";
            mainProgram = "tui";
            platforms = lib.platforms.linux;
          };
        };

      # Phase 3 of the container plan: the curated experiment source
      # tree ($out/opt/llung/{experiments,config.yaml}) that phase 4's
      # image lays over /. Platform-independent (a file copy); the Torch
      # env it is paired with is not. See nix/experiment-source.nix.
      experimentSourceFor =
        system: config:
        import ./nix/experiment-source.nix {
          inherit (sharedFor system) pkgs;
          inherit config;
        };

      # Phase 4: the reusable OCI image builder. Pairs the curated source
      # (experimentSourceFor) with the backend's Torch env (researchFor,
      # so the image and torch-python* share Torch construction) and
      # records the flake revision. See nix/experiment-image.nix.
      experimentImageFor =
        system:
        {
          name,
          tag,
          config,
          defaultRunDir,
          backend ? "cpu",
          gfxVersion ? null,
        }:
        import ./nix/experiment-image.nix {
          inherit (sharedFor system) pkgs;
          inherit
            name
            tag
            backend
            gfxVersion
            defaultRunDir
            ;
          pythonEnv = (researchFor system backend).python_torch;
          experimentRoot = experimentSourceFor system config;
          sourceRevision = self.rev or self.dirtyRev or "dirty";
        };

      # The packaged app: `nix build` / `nix run` / a flake input.
      # Launch it from any directory: that directory is the agents'
      # workspace; everything else is located without the cwd.
      #
      #   research = false → lean: no torch, no ROCm in the closure. The
      #     gpu:torch tool reports torch-python missing at call time.
      #   research = true  → + torch-python (torch, triton, prefix) on
      #     the sandbox PATH; backend = "rocm" (default) adds the AMD
      #     iGPU override, "cpu" keeps the closure ROCm-free (Intel).
      #   cad = true → + cad-python (build123d, ~1 GB); defaults to
      #     `research`. Without it the cad tool reports itself unavailable.
      llungFor =
        system:
        {
          research ? false,
          cad ? research,
          backend ? "rocm",
          sim ? research,
        }:
        let
          inherit (sharedFor system) pkgs python_tool;
          inherit (pkgs) lib;
          unwrapped = llungUnwrappedFor system;
          rs = researchFor system backend;
          # What the agent sandboxes run: resolved from PATH at run time
          # (agent/src/sandbox/closure.rs). Pinning them here makes the
          # sandbox a hermetic store closure even when the app runs
          # outside the devShell — with the system PATH alone it would
          # fall back to (useless, on NixOS) host /usr and /bin binds.
          # systemd-run is deliberately NOT pinned: it must match the
          # running systemd, so it comes from the system PATH (--prefix
          # keeps that searchable after these).
          sandboxRuntime =
            with pkgs;
            [
              bash
              coreutils
              findutils
              gnugrep
              gnused
              gawk
              uv
              git
              # repl interpreters (python, chibi-scheme, futhark + the cc
              # its c backend shells out to; triton's JIT uses gcc too).
              python_tool
              chibi
              futhark
              gcc
              # pdf_read / pdf_view helper (pure Rust, ~20 MB).
              (llungPdfFor system)
            ]
            ++ lib.optionals stdenv.hostPlatform.isLinux [ bubblewrap ]
            ++ lib.optionals research [ rs.torch-interp ]
            ++ lib.optionals cad [ (cadFor system) ]
            ++ lib.optionals sim [ (simFor system) ];
          wrapArgs = [
            "--prefix PATH : ${lib.makeBinPath sandboxRuntime}"
          ]
          ++ lib.optionals (research && backend == "rocm") [
            # repl.rs forwards this into the GPU sandbox; --set-default
            # so a different GPU can override it from the environment.
            "--set-default HSA_OVERRIDE_GFX_VERSION ${rs.gfxVersion}"
          ];
        in
        pkgs.symlinkJoin {
          name = "${
            if research then
              "llung-research"
            else if cad then
              "llung-cad"
            else
              "llung"
          }-${unwrapped.version}";
          paths = [ unwrapped ];
          nativeBuildInputs = [ pkgs.makeWrapper ];
          postBuild = ''
            wrapProgram $out/bin/tui ${lib.concatStringsSep " " wrapArgs}
            ln -s tui $out/bin/llung
            wrapProgram $out/bin/llung-cli ${lib.concatStringsSep " " wrapArgs}
          '';
          passthru = { inherit unwrapped research cad; };
          meta = unwrapped.meta // {
            description =
              "llung: p2p chat with local, sandboxed agents"
              + lib.optionalString research " (+ torch research harness)"
              + lib.optionalString cad " (+ cad tool)";
            mainProgram = "llung";
            platforms = if research && backend == "rocm" then [ "x86_64-linux" ] else lib.platforms.linux;
          };
        };
    in
    {
      devShells = forAllSystems (
        system:
        let
          inherit (sharedFor system) pkgs rustToolchain python_tool;
          inherit (pkgs) lib;

          # Everything needed to hack on the app itself: Rust, the
          # sandbox and the lean repl interpreters. No torch, no ROCm.
          appInputs = [
            rustToolchain
            pkgs.openssl
            pkgs.pkg-config
            pkgs.rust-analyzer
            pkgs.rustfmt
          ]
          ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux [
            pkgs.perf
            # Phase 3 sandbox: proc:bash tool
            pkgs.bubblewrap
          ];
          appPackages = [
            python_tool
            # pdf_read / pdf_view helper (iterate on it with LLUNG_PDF_BIN=target/…)
            (llungPdfFor system)
            pkgs.uv
            pkgs.nodejs
            pkgs.chibi
            pkgs.futhark
          ];
          mkShell = pkgs.mkShell.override { stdenv = pkgs.clangStdenv; };

          app = mkShell {
            buildInputs = appInputs;
            packages = appPackages;
          };

          researchShellFor =
            backend:
            let
              rs = researchFor system backend;
              pythonSet = (mkPythonSets system backend).overrideScope editableOverlay;
              virtualenv = pythonSet.mkVirtualEnv "llung-dev-env" (
                workspace.deps.all
                // {
                  prefix = [ ];
                  boundlessbpe = [ ];
                }
              );
              rocmEnv = pkgs.symlinkJoin {
                name = "rocm-combined";
                paths = with pkgs.rocmPackages; [
                  rocblas
                  hipblas
                  clr # Contains hipcc and the HIP runtime
                  clr.icd # Contains the OpenCL ICD
                  rocminfo # Useful for verifying ROCm detection
                ];
              };
              # ROCm build targets the gfx1150 iGPU; elsewhere plain CPU
              # llama-cpp (swap for llama-cpp-vulkan on Vulkan-capable
              # Intel iGPUs — Haswell+).
              llama-cpp-gpu =
                if backend == "rocm" then
                  (llama-cpp.packages.${system}.rocm.override { useWebUi = false; }).overrideAttrs (old: {
                    webui = null;
                    cmakeFlags = (old.cmakeFlags or [ ]) ++ [
                      "-DAMDGPU_TARGETS=gfx1150"
                      "-DGPU_TARGETS=gfx1150"
                    ];
                  })
                else
                  pkgs.llama-cpp;
              # llama-cpp-gpu = pkgs.llama-cpp.override {
              #   rocmSupport = true;
              #   rocmGpuTargets = [ "gfx1150" ];
              # };
              # llama-cpp-gpu = pkgs.llama-cpp-vulkan;
            in
            mkShell {
              buildInputs =
                appInputs
                ++ [
                  pkgs.vulkan-tools
                  pkgs.clinfo # Useful for verifying GPU detection
                  pkgs.ocl-icd # OpenCL loader
                ]
                ++ lib.optionals (backend == "rocm") [ rocmEnv ];
              packages = appPackages ++ [
                virtualenv
                rs.torch-interp
                (cadFor system)
                (simFor system)
                llama-cpp-gpu
              ];
              env = {
                UV_NO_SYNC = "1";
                UV_PYTHON = pythonSet.python.interpreter;
                UV_PYTHON_DOWNLOADS = "never";
              };
              shellHook = ''
                unset PYTHONPATH
                export REPO_ROOT=$(git rev-parse --show-toplevel)
                export LD_LIBRARY_PATH=${pkgs.ocl-icd}/lib:$LD_LIBRARY_PATH
                # Triton: persist autotune results (prefix kernels re-tune
                # for minutes per process otherwise); keep fp fusion on.
                export TRITON_CACHE_AUTOTUNING=1
                export TRITON_DEFAULT_FP_FUSION=1
              ''
              + lib.optionalString (backend == "rocm") ''
                # Ensure HIP can find the ROCm path if you use the HIP backend
                export HIP_PATH=${pkgs.rocmPackages.clr}
                # Tell the OpenCL loader where to find the AMD ICD
                export OCL_ICD_VENDORS=${pkgs.rocmPackages.clr.icd}/etc/OpenCL/vendors
                # Ensure libraries can find OpenCL and ROCm at runtime
                export LD_LIBRARY_PATH=${rocmEnv}/lib:$LD_LIBRARY_PATH
                export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
                export HSA_OVERRIDE_GFX_VERSION="${rs.gfxVersion}"
              '';
            };
          research = researchShellFor "rocm";
          research-cpu = researchShellFor "cpu";
        in
        {
          inherit app;
          # `use flake` (.envrc) picks default: on Linux the research
          # shell for the detected backend (LLUNG_GPU / amdgpu probe;
          # impure eval), the lean app shell elsewhere (macOS).
          default = if pkgs.stdenv.hostPlatform.isLinux then researchShellFor (gpuBackendFor system) else app;
        }
        // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux { inherit research research-cpu; }
      );

      # Plan C5: `services.llung-host` — the always-on headless host as a
      # systemd USER service (Restart=always, optional idle-inhibit so a
      # laptop keeps serving agents). Linux only; macOS uses the launchd
      # plist in deploy/. Usage:
      #   imports = [ llung.homeManagerModules.llung-host ];
      #   services.llung-host.enable = true;
      #   services.llung-host.environment.LLUNG_RELAY = "/ip4/…/tcp/4001/p2p/…";
      homeManagerModules.llung-host =
        {
          config,
          lib,
          pkgs,
          ...
        }:
        let
          cfg = config.services.llung-host;
        in
        {
          options.services.llung-host = {
            enable = lib.mkEnableOption "llung always-on headless host";
            package = lib.mkOption {
              type = lib.types.package;
              default = self.packages.${pkgs.system}.llung;
              defaultText = "llung (this flake)";
              description = "Package providing the wrapped `llung-cli` binary.";
            };
            extraArgs = lib.mkOption {
              type = lib.types.listOf lib.types.str;
              default = [ ];
              example = [ "--json" ];
              description = "Extra CLI flags after `--headless`.";
            };
            environment = lib.mkOption {
              type = lib.types.attrsOf lib.types.str;
              default = { };
              example = {
                LLUNG_RELAY = "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooW…";
                LLUNG_LOG_FILE = "%h/.local/state/llung/llung.log";
              };
              description = "Environment for the host process.";
            };
            inhibitSleep = lib.mkOption {
              type = lib.types.bool;
              default = true;
              description = "Hold a systemd idle-inhibit lock while running: a sleeping laptop is an offline peer (plan C5).";
            };
          };
          config = lib.mkIf cfg.enable {
            systemd.user.services.llung-host = {
              Unit = {
                Description = "llung headless host (p2p chat + agents)";
                After = [ "network-online.target" ];
                Wants = [ "network-online.target" ];
              };
              Service = {
                ExecStart =
                  (lib.optionalString cfg.inhibitSleep "${pkgs.systemd}/bin/systemd-inhibit --what=idle --why=llung-host-must-stay-reachable --mode=block ")
                  + "${cfg.package}/bin/llung-cli --headless"
                  + lib.optionalString (cfg.extraArgs != [ ]) (" " + lib.concatStringsSep " " cfg.extraArgs);
                Restart = "always";
                RestartSec = 5;
                Environment = lib.mapAttrsToList (k: v: "${k}=${v}") cfg.environment;
              };
              Install.WantedBy = [ "default.target" ];
            };
          };
        };

      packages = forAllSystems (
        system:
        {
          # The app (`nix run`, `nix build`, or a flake input's
          # packages.${system}.default). Lean: no torch.
          default = llungFor system { };
          llung = llungFor system { };
          # `nix run .#llung-research`: + the torch research harness (ROCm).
          llung-research = llungFor system { research = true; };
          # CPU-torch variant: any Linux box (old Intel ThinkPad etc.).
          llung-research-cpu = llungFor system {
            research = true;
            backend = "cpu";
          };
          llung-unwrapped = llungUnwrappedFor system;
          # The trainer interpreter on its own (`nix shell .#torch-python`).
          torch-python = (researchFor system "rocm").torch-interp;
          torch-python-cpu = (researchFor system "cpu").torch-interp;
          # `nix run .#llung-cad`: lean app + the cad tool (no torch).
          llung-cad = llungFor system { cad = true; };
          # The cad interpreter on its own (`nix shell .#cad-python`).
          cad-python = cadFor system;
          # The pdf_read helper on its own (`nix run .#llung-pdf -- x.pdf`).
          llung-pdf = llungPdfFor system;
          sim-python = simFor system;

          llung-relay = llungRelayFor system;
          # Phase 3: the curated source tree baked into mux-cmhc images
          # ($out/opt/llung/{experiments,config.yaml}). Verify a store-path
          # CPU check with:
          #   nix build .#mux-cmhc-source
          #   nix shell .#torch-python-cpu -c torch-python \
          #     result/opt/llung/experiments/core/cli.py check \
          #     result/opt/llung/config.yaml --device cpu
          mux-cmhc-source = experimentSourceFor system ./experiments/configs/mux-cmhc.yaml;
          # The python research env that used to be `default`.
          python-env = pythonSets.${system}.mkVirtualEnv "llung-env" workspace.deps.default;
          python-env-cpu = (mkPythonSets system "cpu").mkVirtualEnv "llung-env" workspace.deps.default;
        }
        # Phase 4: experiment OCI images. x86_64-linux only (the Torch
        # wheels/closures and dockerTools target it); Darwin/other stay
        # lazy and unaffected. Build without Docker or a GPU:
        #   nix build .#mux-cmhc-image-cpu && docker load -i result
        // lib.optionalAttrs (system == "x86_64-linux") {
          mux-cmhc-image-cpu = experimentImageFor system {
            name = "llung/mux-cmhc";
            tag = "cpu";
            backend = "cpu";
            config = ./experiments/configs/mux-cmhc.yaml;
            defaultRunDir = "/runs/mux-cmhc";
          };
          # ROCm variant: same code + config, AMD user-space Torch closure
          # (no kernel driver). Builds GPU-free; run it on a ROCm host with
          # --device=/dev/kfd --device=/dev/dri (phase 5). gfxVersion is the
          # gfx1150 iGPU default, overridable at run time.
          mux-cmhc-image-rocm = experimentImageFor system {
            name = "llung/mux-cmhc";
            tag = "rocm";
            backend = "rocm";
            config = ./experiments/configs/mux-cmhc.yaml;
            defaultRunDir = "/runs/mux-cmhc";
            gfxVersion = (researchFor system "rocm").gfxVersion;
          };
          # NVIDIA/CUDA variant (phase 4b): nixpkgs' prebuilt torch-bin
          # (torch-2.15.0+cu132-cp314) + triton-bin + torchvision-bin, same
          # versions as uv.lock. A container input only — not added to
          # llungFor / gpuBackendFor / devShells (no local NVIDIA host). The
          # image redistributes unfree NVIDIA binaries (cuDNN, cuBLAS,
          # ptxas, ...): push to a PRIVATE registry only.
          torch-python-cuda = (researchFor system "cuda").torch-interp;
          python-env-cuda = (mkPythonSets system "cuda").mkVirtualEnv "llung-env" workspace.deps.default;
          mux-cmhc-image-cuda = experimentImageFor system {
            name = "llung/mux-cmhc";
            tag = "cuda";
            backend = "cuda";
            config = ./experiments/configs/mux-cmhc.yaml;
            defaultRunDir = "/runs/mux-cmhc";
          };
        }
      );

      # Phase 6: a daemon-free acceptance check. Runs the canonical config
      # through the EXACT Nix CPU Torch interpreter against the curated
      # source store path (`cli.py check`), so `nix flake check` catches a
      # broken config, a missing plug-in file, or a host-path leak without
      # Docker or a GPU. Docker-dependent assertions live in
      # scripts/smoke-experiment-image.sh instead.
      checks.x86_64-linux =
        let
          system = "x86_64-linux";
          inherit (sharedFor system) pkgs;
          src = experimentSourceFor system ./experiments/configs/mux-cmhc.yaml;
          py = (researchFor system "cpu").python_torch;
        in
        {
          mux-cmhc-check = pkgs.runCommand "mux-cmhc-check" { nativeBuildInputs = [ py ]; } ''
            export HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1
            ${py}/bin/python ${src}/opt/llung/experiments/core/cli.py \
              check ${src}/opt/llung/config.yaml --device cpu | tee "$out"
          '';
        };
    };
}

# export PYTHONPATH="$REPO_ROOT/external/nanochat''${PYTHONPATH:+:$PYTHONPATH}"
