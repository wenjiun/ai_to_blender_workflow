Requirement: Blender CLI and bpy setup

1. Use generate_turnaround in AI Chat (e.g. Gemini with Nano Banana) with a reference image to generate turnaround.png
2. Move the turnaround.png into a new folder (e.g. explorer_bot) in bots
3. Use generate_spec in AI Chat with the turnaround.png plus all 3 scripts in the core (just to make sure all names of parts are consistent) to generate spec.json and model.py (in the same folder as the turnaround.png). Make sure to edit the bot_name and material_prefix.
4. Run run_bot.bat [New Folder Name]
