<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="desktop/src-tauri/icons/icon-dark.png">
    <img src="desktop/src-tauri/icons/icon.png" alt="Babble" width="128">
  </picture>
</p>

<h1 align="center">Babble</h1>

<p align="center">Audiobooks with a cast of voices, and voice training, on Apple Silicon Macs. Free and open source.</p>

## Features

-Allows generation of music and sound effects to enhance audiobook immersion

-Speaker Auto detection for generating multi cast audiobooks(beta)

-Voice cloning 

-Voice Design 

-Streamlined cloud fine-tuning for one to one voice cloning

-Auto SFX tagging via AI API(local version available)

-Cloud and local Audiobook generation

-In-app updater




## Download

**[Babble Beta 2](https://github.com/Laking22/babble/releases/tag/v0.2.0)**: pick the file for your computer.

- **Mac** (Apple Silicon, macOS 14 or later): `Babble_…_mac_aarch64.zip`. Unzip it and move Babble to Applications.
  open **System Settings → Privacy & Security** and click
  **Open Anyway**.
- **Windows** (`…_x64-setup.exe`) and **Linux** (`.AppImage` or `.deb`): in testing.




## Take a Listen

**The original:** Mil Nicholson reading *Great Expectations*, chapter 1
(5 min, LibriVox, public domain). This is the original voice the fine-tuned voice was trained on.

Models pick up tone and habits of what they were trained on. A voice trained on a slow, calm, romance narrator will narrate an action story poorly. Models may also learn to change tone and pitch for different speaking characters, however voices may not be constant. 

https://github.com/user-attachments/assets/d87b1308-4706-4738-b99d-8a714c838fcf

**In Babble:** the same voice as a fine-tuned Qwen clone. Each story's sounds were directed by a different model. Models do not determine the quality of sounds played, only what and when sounds are played.

<details>
<summary><b>Action</b></summary>

**Opus 5.5**

https://github.com/user-attachments/assets/29ac64c8-2ad5-46ea-a8f7-ef75f62f84c3

**Sonnet 5.5**

https://github.com/user-attachments/assets/b4ba8baa-c57e-46ad-ba38-8f64a5f74780

**Haiku 5.5**

https://github.com/user-attachments/assets/23e03d30-20bd-4755-8fff-43e965f9261c

</details>

<details>
<summary><b>Fantasy</b></summary>

**Opus 5.5**

https://github.com/user-attachments/assets/d9dd6ed9-90b2-491d-8783-cd02a41f9e3c

**Sonnet 5.5**

https://github.com/user-attachments/assets/ed04cfbf-3163-4e34-a4cc-1f7b9df6dc71

**Haiku 5.5**

https://github.com/user-attachments/assets/21d904c0-0e4f-4c9e-970d-7871eafa1896

</details>

<details>
<summary><b>Romance</b></summary>

**Opus 5.5**

https://github.com/user-attachments/assets/187e0854-9ded-45aa-894b-e92895d9c7f5

**Sonnet 5.5**

https://github.com/user-attachments/assets/2ba2dd57-ce3a-4e46-8420-89c9d3632910

</details>

<details>
<summary><b>Mystery</b></summary>

**Opus 5.5**

https://github.com/user-attachments/assets/610349e5-858f-41f4-bc41-025238399235

**Sonnet 5.5**

https://github.com/user-attachments/assets/9097477f-f157-4523-9194-5f49e6496c11

**Haiku 5.5**

https://github.com/user-attachments/assets/ad6eab63-91d5-4740-8408-dce5013198c0

</details>





## License

Babble is free software under the [GNU General Public License v3.0 or later](LICENSE): you can use, change and
share it, and anything you share that's built on it must be open source under the same license.

The Stable Audio 3 code in `narrator/vendor/stable_audio_3` is MIT (see its LICENSE). The models, voices and sounds
Babble downloads have their own licenses, which Babble shows where they're used.
