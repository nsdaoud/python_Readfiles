import subprocess

ISPRING = r"C:\Program Files\iSpring\iSpring SDK\iSpringSDK.exe"  # adjust
pptx = r"C:\Work\deck.pptx"
out_index = r"C:\Work\deck_html\index.html"

subprocess.check_call([ISPRING, "generate-html", pptx, out_index])