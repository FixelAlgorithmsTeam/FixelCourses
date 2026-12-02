# Assets Folder

This folder keeps assets for the repository.

## Encrypted Assets

The sensitive assets are encrypted by `git-crypt`.  
_Encryption_ and _Decryption_ happen automatically through Git filters.

### Matching

The `PowerShell` commands for matching from the root:
 - `New-Item -ItemType SymbolicLink -Path A_..._.md  -Target Assets\Asset001.ast`
 - `New-Item -ItemType SymbolicLink -Path C_..._.md  -Target Assets\Asset002.ast`
 - `New-Item -ItemType SymbolicLink -Path P_..._.md  -Target Assets\Asset003.ast`
 - `New-Item -ItemType SymbolicLink -Path T_..._.md  -Target Assets\Asset004.ast`

It requires PowerShell 7.x to generate relative links.  
Other wise use:

 - `cmd /c mklink A_..._.md Assets\Asset001.ast`
 - `cmd /c mklink C_..._.md Assets\Asset002.ast`
 - `cmd /c mklink P_..._.md Assets\Asset003.ast`
 - `cmd /c mklink T_..._.md Assets\Asset004.ast`

### Initial Setup

1. Make `git-crypt` available to the Git client.
2. Initialize encryption once in this repository:

   ```powershell
   git-crypt init
   ```

3. Add `filter=git-crypt` and `diff=git-crypt` attributes for the intended asset files in the repository's `.gitattributes`:

   ```git
   /Assets/*.ast filter=git-crypt diff=git-crypt !merge
   ```

4. Export the repository key to a secure location outside the repository and keep a backup:

   ```powershell
   git-crypt export-key '<PathTo>\FixelCoursesKey.key'
   ```

5. Check the encryption status before committing:

   ```powershell
   git-crypt status -e #<! Shows only encrypted files
   # git-crypt status #<! Shows all files status
   ```

6. Files committed in plaintext before encryption remain readable in history.

Remarks:

 - The [Alejandro Ortiz - `git-crypt-windows-builds`](https://github.com/ja-ortiz-uniandes/git-crypt-windows-builds) repository supplies `git-exe` for Windows.
 - On Git Fork: Copy `git-crypt.exe` to `AppData\Local\Fork\gitInstance\x.y.z\mingw64\bin`.
 - On SmartGit: Copy `git-crypt.exe` to `SmartGit\git\mingw64\bin`.

### Clones

1. Clone the repository.
2. Unlock the repository with the key:

```powershell
git-crypt unlock '<PathTo>\FixelCoursesKey.key'
```

3. Edit, stage, commit, pull and push the assets normally.  
   The tool, `git-crypt`, encrypts their contents in Git and decrypts them in the working tree.
