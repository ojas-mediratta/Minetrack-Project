# Minetrack
Tools for Minecraft Neural Network Interaction. **DISCLAIMER: Mod is built for 1.21.11 Java**

## Tool Setup
* Install [JDK 21](https://docs.fabricmc.net/develop/getting-started/setting-up#install-jdk-21)
* Install [IntelliJ with "Minecraft Development" plugin](https://docs.fabricmc.net/develop/getting-started/intellij-idea/setting-up)
* Install FFmpeg:
    - For MacOS: do `brew install ffmpeg` -- Homebrew installation guide [here](https://brew.sh/)
    - For Linux: do `sudo apt install ffmpeg`
    - For Windows: download directly from [official FFmpeg website](https://ffmpeg.org/download.html) or use winget

## Setup Instructions
1. Open IntelliJ Idea app and select open folder path as `minetrack/mods/fabric/vision-data-collector`

2. Wait until project is initialized

3. Click `gradle` icon on right side 

    ![gradle icon](images/gradle.png)

4. There are two ways to run the mod:

    a. To run client from Intelli J `tasks` -> `fabric` -> `runClient`

    b. To export the mod as a `.jar` go to `tasks` -> `build` -> `jar`. `.jar` can be found under `vision-data-collector/build/devlibs` ***(WARNING: Compatability with other mods is not guaranteed!)*** -> Sodium and Lithium appear to work.

5. After Minecraft client boots up, make sure to change following settings:
    - In `Options` menu, set `FOV` slider to 90
    - Afterwards go to `Accessibility Settings` and change the following settings:
        - `View Bobbing`: `OFF`
        - `Distortion Effects`: `OFF`
        - `FOV Effects`: `OFF`

    Your settings should look this:

    ![options settings](images/options.png)

    ![accessibility settings](images/accessibility.png)

6. **(OPTIONAL)** If you want to conserve storage (since 1min of gameplay = 1GB) then you can toggle off depth recording by editing `vision_collector.properties` in `vision-data-collector/run/config/` and setting `capture_depth=0`.

7. Once you start playing press `J` to start recording and `K` to stop recording. 
    - **NOTE: If you're playing in Creative mode, try to minimize flying as it could alter motion tracking.**

8. Go into `mods/fabric/vision-data-collector/run` to retrieve output folders associated with runs (run name is based off run start time).

## Data Collection 
Each person is responsible for collecting data for 1-2 major biome category. We will capture ~20 minutes for each biome area, with 10 minutes with mobs off and 10 minutes with mobs on (creative or survival is fine for both). We are also aiming to capture 30-60 seconds of rain for outdoor areas. 
### Manipulating Mobs
To turn mobs off, type the following commands into Minecraft (use / to bring up the command prompt, you need to have commands enabled):
`/gamerule spawn_mobs false`\
then run a couple times:\
`/kill @e[type=!player,type=!#minecraft:boat,type=!minecraft:armor_stand,type=!minecraft:item_frame]`\
then wait a few seconds for mobs to despawn.
When recording with mobs off the top left of the screen should look like this:
![recording without mobs present...](<images/recording_without_mobs_present.png>)\
To turn mobs back on, use the following command:
`/gamerule spawn_mobs true`\
When recording with mobs present the top left of the screen should look like this:
![recording with mobs present...](images/recording_with_mobs_present.png)\
Be warned some mobs (like villagers) don't really come back so it might be advisable to record the mobs on portion first or record with two different worlds.



### Area Assignments
**Aaron:** 
- Nether
    - Nether Fortress
    - Bastions
    - Other sub-biomes

**Auryn:** 
- River/Oceans 
    - Ocean Monument
- Forests
    - Mansions

**Isaac:**
- Deserts/Badlands
    - Pyramids
    - (OPTIONAL) Abandoned Mineshafts
- Jungle
    - Bamboo Jungle

**Ojas:**
- Plains

**Edmond:**
- Tundra/Taiga/Icy
    - Mountains
    - Ice Spikes
- Caves 
