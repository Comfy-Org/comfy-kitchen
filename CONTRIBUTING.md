# Contributing to ComfyKitchen

Welcome, and thank you for your interest in contributing to ComfyKitchen!

## License

By contributing to ComfyKitchen, you agree that your contributions will be licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## Developer Certificate of Origin (DCO)

All contributions to this project must be accompanied by a Developer Certificate of Origin (DCO) sign-off. This certifies that you have the right to submit your contribution and agree to the terms below.

### Developer Certificate of Origin

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

# Local source-wheel builds

`CMAKE_BUILD_PARALLEL_LEVEL` sets the number of concurrent native build jobs.
When it is unset, the build uses the available logical CPU count.

An application that manages its own build workspace can set
`COMFY_KITCHEN_NATIVE_BUILD_DIR` to an absolute path. CMake configuration and
objects and linked extensions for CUDA and HIP are kept in separate
subdirectories. Setuptools copies each linked extension into fresh wheel
staging after CMake succeeds. Use a fresh setuptools build directory after a
source change to avoid packaging files removed from the source tree.

The application must serialize use of each native directory and invalidate it
when the source directory, toolchain, build dependencies, ABI, generator or
build settings become incompatible. A fresh native directory is the default
when the application creates a fresh checkout without setting this variable.

`LOCAL_BUILD_INPUTS_VERSION = 1` declares that a local wheel build consumes
the source tree, resolved build dependencies, the Python ABI and the selected
toolchain and its options. Build-system changes that add inputs such as Git
metadata, files from outside those locations, or network-generated sources
must update this declaration and define how callers identify the new inputs.

