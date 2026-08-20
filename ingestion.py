from pypdf import PdfReader
print("ca marche")

reader = PdfReader("/home/gueye/Documents/nv/pdf1.pdf")

text_complet=""
for page in reader.pages:
    text_complet+=page.extract_text()
print(len(text_complet))

def decouper_en_chunks(text,taille=500,overlap=50):
    debut=0
    chunks=[]
    while debut<len(text):
        fin=debut+taille
        chunks.append(text[debut:fin])
        debut+=taille-overlap
    return chunks

chunks= decouper_en_chunks(text_complet)
print(len(chunks))
print(chunks[0])
print("-----------------------------")
print(chunks[1])