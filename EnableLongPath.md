# Fixel Courses - Enable Long Path Support on Windows

[![](./FixelAlgorithmsLogo.png)](https://fixelalgorithms.gitlab.io)

[![Visitors](https://img.shields.io/badge/Fixel-Algorithms-blue)](https://fixelalgorithms.gitlab.io)
[![Visitors](https://api.visitorbadge.io/api/combined?path=https%3A%2F%2Fgithub.com%2FRoyiAvital%2FStackExchangeCodes&labelColor=%23f47373&countColor=%23555555&style=plastic)](https://github.com/FixelAlgorithmsTeam/FixelCourses) <!-- https://www.visitorbadge.io -->

This guide shows how to enable _Long Path Support_ on Windows (See [Maximum Path Length Limitation](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation)).

## Motivation

By default, Windows limits file paths to 260 characters (`MAX_PATH`).  
Python environments managed by _Conda_ or _MicroMamba_ often create deeply nested package directories that exceed this limit.  
Enabling _Long Path Support_ prevents installation and runtime errors caused by long file paths.

> [!NOTE]
> Enabling the feature requires _Administrator_ privileges on the system.

## Checking the Long Path Feature Status

In order to check if the feature is enabled follow these steps:

1. Open _Windows Terminal_  
   Search for `Terminal` in the Windows _Start_ menu.
2. _PowerShell_  
   Run the Windows PowerShell Profile (Default in most cases).
3. Run _Registry_ Query  
   Run the following command:

   ```powershell
   (Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem").LongPathsEnabled
   ```

   If the answer is `1` the feature is enabled. If the value is `0` the feature must be enabled.


![](https://i.imgur.com/AVfWC6P.png)
<!-- ![](https://i.postimg.cc/wTtSmwDr/Check-Long-Path-Support.png) -->

In the case above, the feature is disabled.

## Enable Long Path Support

There are 2 main options to enable the feature:

 - Using Windows Settings.
 - Using PowerShell (Recommended).

Both require _Administrator_ privileges on the machine.

### Enable Long Path Support by Windows Settings

> [!NOTE]
> This method is verified on Windows 11.

1. Open Windows Settings  
   Search for `Settings` in the Windows _Start_ menu.
2. Advanced  
   Go to `System -> Advanced`.
3. Enable Long Paths  
   Turn `Enable long paths` to `On`.

![](https://i.imgur.com/x7pmhAE.png)
<!-- ![](https://i.postimg.cc/2mxvMzn5/Enable-Long-Path-Windows-Settings.png) -->

### Enable Long Path Support by Windows PowerShell

1. Open PowerShell as _Administrator_  
   In Windows Terminal, right click on the PowerShell Profile.  
   Choose `Run as Administrator`.
2. Enable Long Path Support  
   Run the following command:

   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
   ```

3. Close  
   Close all Windows Terminal sessions.  
   This step verifies the next step does not use _Administrator_ privileges.
4. Verify  
   Open Windows Terminal in the PowerShell profile.  
   Run the following command:

   ```powershell
   (Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem").LongPathsEnabled
   ```

   The return value should be `1`.

![](https://i.imgur.com/EhwBsDm.png)
<!-- ![](https://i.postimg.cc/QtFcNKW4/Run-As-Admin.png) -->

![](https://i.imgur.com/Fquxu8b.png)
<!-- ![](https://i.postimg.cc/WznNQX1D/Enable-Long-Path.png) -->

![](https://i.imgur.com/JTuTs09.png)
<!-- ![](https://i.postimg.cc/50mW0jdD/Verify-Long-Path-Support.png) -->