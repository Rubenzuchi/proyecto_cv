input_file = "./data/b-mod_lines/train.easy"
output_file = "./data/b-mod_lines/train_easy_fixed.txt"

with open(input_file, "r", encoding="utf-8") as infile, open(
    output_file, "w", encoding="utf-8"
) as outfile:
    for line in infile:
        line = line.strip()
        if not line:
            continue

        # Indicates to just divide by the first space
        parts = line.split(" ", 1)

        if len(parts) == 2:
            img_name, text = parts[0], parts[1]
            # Writes the name, one TAB (\t) and whole transcription
            outfile.write(f"{img_name}\t{text}\n")

print("¡Archivo corregido con éxito!")
