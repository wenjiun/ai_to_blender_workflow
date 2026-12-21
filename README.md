Requirement: Blender CLI setup correctly (blender is in PATH)

1. Use generate_turnaround (a prompt template) in AI Chat (e.g. Gemini with Nano Banana) with a reference image to generate turnaround.png
2. Move the turnaround.png into a new folder (e.g. explorer_bot) in bots
3. Use generate_spec (another prompt template) in AI Chat with the turnaround.png plus all 3 scripts in the core (just to make sure all bone names and helper signatures are consistent) to generate spec.json and model.py (in the same folder as the turnaround.png). Make sure to edit the bot_name, material_prefix and height_m.
4. Run run_bot.bat [New Folder Name] (e.g. run_bot.bat explorer_bot)
