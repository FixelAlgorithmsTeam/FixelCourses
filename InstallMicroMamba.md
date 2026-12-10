# Fixel Courses - Install Conda Environment with MicroMamba Package Manager

[![](./FixelAlgorithmsLogo.png)](https://fixelalgorithms.gitlab.io)

[![Visitors](https://img.shields.io/badge/Fixel-Algorithms-blue)](https://fixelalgorithms.gitlab.io)
[![Visitors](https://api.visitorbadge.io/api/combined?path=https%3A%2F%2Fgithub.com%2FRoyiAvital%2FStackExchangeCodes&labelColor=%23f47373&countColor=%23555555&style=plastic)](https://github.com/FixelAlgorithmsTeam/FixelCourses) <!-- https://www.visitorbadge.io -->

This guide shows how to install [MicroMamba](https://github.com/mamba-org/mamba) on a Windows Computer.  
The installation is configured to be _Portable_, hence does not affect any other configuration on the computer.  
_MicroMamba_ is a _Conda Package Manager_ which is known for being a fast solver of the environment.

## Motivation

Courses often require specific versions of Python, PyTorch, CUDA and scientific libraries.  
A portable _MicroMamba_ installation keeps each course in an isolated _Conda Environment_ without modifying system Python installations or global settings.  
The fast `micromamba` solver makes creating and updating environments quick and reliable.

## Overview

```mermaid
flowchart TD
 subgraph E1["Environments"]
        C["EnvC"]
        B["EnvB"]
        A["EnvA"]
  end
    F["🗎Env.yml"] --> S["Solver"]
    S --> C
    Comm["Command Line"] --"activate"--> A
    PyFile["🗎PythonFile"] --"python &lt;MyFile.py&gt;"--> A
    S@{ shape: diam}
    style A stroke:#2962FF
```

A _Conda Environment_ is composed of a few components:

 - An Environment Definition File  
   A file which defines the environment name and packages to be installed.  
   A package definition may include [Package Match Specifications](https://docs.conda.io/projects/conda-build/en/stable/resources/package-spec.html#package-match-specifications).
 - A Conda Solver  
   Given an environment file (Or other specification format) it solves a specific package given the constraints.  
   In case the constraints are not solvable (at least by the solver), it will fail.  
   Otherwise, it will generate a new environment with the specified name.
 - Environments Defined on the Hard Disk  
   On the Hard Disk there might be several environments which can co exist independently.  
   Environment is defined by the Python interpreter and site packages available to it.  
   Each session (CLI / VS Code / PyCharm / etc...) can be attached to a single environment.  
   **Remark**: It means any VS Code instance may be connected to a single activated environment. Yet there might be several instances of VS Code.
 - Activated Environment  
   Using the package manager one may activate an environment.  
   Activated environment defines system variables which activates a specific combination of a Python interpreter and site packages.

> [!NOTE]
> To use a specific _Conda Environment_ using _MicroMamba_ one should activate the environment: `micromamba activate <EnvName>`.  
> Then anything launched from this process will inherit the _System Variables_ configured by the environment.

> [!TIP]
> Launch the IDE (VS Code, PyCharm, Spyder) from a command line where the environment is activated.

This guide is composed of the following high level steps:

 - Prerequisites  
   Requirements to be able to successfully accomplish all steps.
 - Installing MicroMamba Package Manager  
   Creating a _portable_ installation of _MicroMamba_ and configure _Windows Terminal_ profile to launch it.
 - Installing a Conda Environment  
   Install a _Conda Environment_ given a specification file.
 - Activating Conda Environment  
   Activating an environment and launching VS Code from it.

## Prerequisites

 - Windows 10 / Windows 11.
 - [Windows Terminal](https://github.com/microsoft/terminal) installed.  
   It is recommended to install it using [Windows Store - Terminal](https://apps.microsoft.com/detail/9n0dx20hk701).  
   It is recommended to set [_Windows Terminal_ as the default terminal](https://superuser.com/questions/1789185).
 - Long Path Support  
   The _Long Path Support_ on Windows is enabled on the machine. This feature is required by `micromamba`.  
   Enabling it requires _Administrator_ privileges. See [Enable Long Path Support on Windows](./EnableLongPath.md).
 - The [VS Code](https://code.visualstudio.com) editor is installed and available on the system path variable.
 - Microsoft C and C++ (MSVC) Runtime Libraries  
   Install the latest [Microsoft C and C++ (MSVC) Runtime Libraries](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

## Install MicroMamba Package Manager

1. `PythonMamba` Folder  
   Create a folder for the _MicroMamba_ environment.  
   It is suggested to create it in `C:\Users\<UserName>\PythonMamba`.  
   Yet it may be created anywhere, as long as all paths are adjusted accordingly.  
   **The folder path must contain only English letters, digits and `_`, `-` or `.` (No spaces)**.  
   If the user name contains spaces or non English characters, use a different folder, e.g. `C:\PythonMamba`.  
   The `PythonMamba.ps1` script stops with an error on an invalid path.
2. Download MicroMamba  
    - Go to [MicroMamba Releases repository](https://github.com/mamba-org/micromamba-releases).  
    - Locate the latest release on the [Release Pages](https://github.com/mamba-org/micromamba-releases/releases).
    - Download the file for **Windows**. Its pattern should be `micromamba-win-64.exe`.  
      You may need to click `Show all <> assets`.
    - Put the file inside `C:\Users\<UserName>\PythonMamba`.
    - **Rename the file** into `micromamba.exe`.
3. Download MicroMamba Script  
   Download the file [`PythonMamba.ps1`](./PythonMamba.ps1) from the [repository root](./).  
   Put the file in `C:\Users\<UserName>\PythonMamba`.
4. Download the MicroMamba Icon  
   Download the file [`PythonMamba.png`](./PythonMamba.png) from the [repository root](./).  
   Put the file in `C:\Users\<UserName>\PythonMamba`.
5. Configure _Windows Terminal_  
    - Open _Windows Terminal_.
    - Open the settings tab.
    - Click on `Add new profile`.  
      Choose `New empty profile`.
    - Set the `Name` property to `PythonMamba`.
    - Set the `Command line` property to:

      ```cmd
      %SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe -ExecutionPolicy Bypass -NoExit -File "<PathPythonMamba>\PythonMamba.ps1"
      ```

      Replace `<PathPythonMamba>` with the folder path.
    - Set the `Icon` property to `<PathPythonMamba>\PythonMamba.png`.  
      You may choose `Browse` and navigate manually.
    - Click `Save`.
6. Open `PythonMamba`  
   Run the `PythonMamba` profile from _Windows Terminal_.
7. Validate the Installation  
   Run the following command to verify installation:

   ```powershell
   micromamba --version
   ```

   From now on auto complete using `Tab` will be available.

The end game of the process is a single folder with 3 files: `micromamba.exe`, `PythonMamba.ps1` and `PythonMamba.png`.  
Then create a _Windows Terminal_ profile which executes the `PythonMamba.ps1` script.  
The script creates a `User` folder beside itself, sets `MAMBA_ROOT_PREFIX` to its own folder and redirects user profile environment variables into `User`, which makes the setup portable.

## Create a Conda Environment

Creating an environment requires a specification.  
One way to define a specification is using a [Conda Format YAML file](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#create-env-file-manually).

> [!NOTE]
> Each course defines its own environment file.  
> For example the `AI Program 2026_02` has [AI Program 2026_02 `EnvConda.yml`](./AIProgram/2026_02/EnvConda.yml).

1. Download the Environment Specification File  
   Download the environment file specific to the course.  
   Move into a folder with a known path.
2. Open a Terminal Session  
   Open _Windows Terminal_ using the `PythonMamba` profile.
3. Create the Environment  
   Run the following command with the path to the YAML file of the course:

   ```powershell
   micromamba create -f <Path\To\File\EnvConda.yml>
   ```

4. Approve the Installation of the Packages  
   The _MicroMamba Package Manager_ will solve the specification file into a specific list of packages to be installed.  
   Confirm the installation.

> [!TIP]
> The `micromamba` command can replace `conda` in most commands.  
> Yet there are subtle differences as described in [MicroMamba User Guide](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html).

## Activating Conda Environment

1. Open a Terminal Session  
   Open _Windows Terminal_ using the `PythonMamba` profile.
2. Activate the Environment  
   Using the name defined for the course environment (See the `name` field in the specification file) run:

   ```powershell
   micromamba activate <EnvName>
   ```

3. Launch IDE  
   Launch VS Code from the session command line by running:

   ```powershell
   code
   ```

4. Choose Kernel  
   Choose the appropriate Kernel in VS Code.


> [!TIP]
> One may use a different IDE. Yet it is important to launch it from the activated environment.

## Remarks

### The Command Line

The _Windows Terminal_ profile runs the following command:

```cmd
%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe -ExecutionPolicy Bypass -NoExit -File "<PathPythonMamba>\PythonMamba.ps1"
```

The `-ExecutionPolicy Bypass` parameter should allow the file to run.  
In case the system does not run the script, the system policy should be changed to allow running scripts.  
See [`Set-ExecutionPolicy`](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.security/set-executionpolicy).

1. Open `Windows PowerShell` profile as _Administrator_.
2. Run:

   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```

### Selecting an Interpreter Manually in VS Code

In order to manually enter a path to a Python interpreter:

1. Launch VS Code Command Palette  
   Use <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>p</kbd> to launch VS Code _Command Palette_.
2. Search for `Python: Select Interpreter`  
   In the text box start typing `Python: Select Interpreter` and choose the option.
3. Browse to Select the Python Interpreter  
   You may enter the path or browse to select an interpreter.

![](https://i.imgur.com/0tlfrEv.png)
<!-- ![](https://i.postimg.cc/9fBv3G8W/image.png) -->


### Images of the Installation Phase

**Remark**: Naming (Files / folders) may be different from above. Stick to the above.

Downloading MicroMamba (Download the latest version available):

![](https://i.imgur.com/qF2aisQ.png)
<!-- ![](https://i.postimg.cc/658ngMKn/image.png) -->


<!-- ![](https://i.imgur.com/qd8SkzA.png) -->
<!-- ![](https://i.postimg.cc/jqpL1RvG/image.png) -->

<!-- ![](https://i.imgur.com/CEohdVS.png) -->
<!-- https://i.postimg.cc/j5GdBh6z/CEohdVS.png -->

The end game (3 files in the same folder, You may call the folder as you wish):

![](https://i.imgur.com/q6v4MgN.png)
<!-- ![](https://postimg.cc/YvrmGzD4/4b984d55) -->

The Button Down menu in _Windows Terminal_ for Settings or choosing a Profile:

![](https://i.imgur.com/X1HnfTS.png)
<!-- ![](https://i.postimg.cc/0NnSghr7/image.png) -->

The Settings page to add a new profile:

![](https://i.imgur.com/okGMJP2.png)
<!-- ![](https://i.postimg.cc/tJKZtjmG/image.png) -->

Run the new set profile:

![](https://i.imgur.com/ebYB4v1.png)
<!-- ![](https://i.postimg.cc/Y2W6nrQW/image.png) -->

In case [Microsoft C and C++ (MSVC) Runtime Libraries](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) are not installed the following error will be shown:

![](https://i.imgur.com/8Am9VFF.png)
<!-- ![](https://i.postimg.cc/QdSgSd7B/1.png) -->
