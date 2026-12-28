import hashlib
import io
import re
from html.parser import HTMLParser
from pathlib import Path
from .models import Chunk, Section
from .providers import cosine

SUPPORTED = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}

def clean(text):
    return re.sub(r"\n{3,}", "\n\n", "\n".join(x.rstrip() for x in text.replace("\r\n","\n").replace("\r","\n").split("\n"))).strip()

class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0
    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1
        if not self.hidden:
            if re.fullmatch(r"h[1-6]", tag):
                self.parts.append("\n" + "#" * int(tag[1]) + " ")
            elif tag in {"p","div","li","br","tr","section","pre"}:
                self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.hidden:
            self.hidden -= 1
        if not self.hidden and (tag in {"p","div","li","tr","section","pre"} or re.fullmatch(r"h[1-6]", tag)):
            self.parts.append("\n")
    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

def sections_from_text(text, default):
    result, heading, lines = [], default, []
    for line in text.splitlines():
        m = re.match(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$", line)
        if m:
            if clean("\n".join(lines)):
                result.append(Section(heading, clean("\n".join(lines))))
            heading, lines = m.group(1), []
        else:
            lines.append(line)
    if clean("\n".join(lines)):
        result.append(Section(heading, clean("\n".join(lines))))
    return result

def load_document(filename, raw):
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix}")
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported")
        sections = [Section(f"Page {i+1}", clean(page.extract_text() or ""), i+1)
                    for i,page in enumerate(reader.pages)]
        sections = [s for s in sections if s.text]
    else:
        text = raw.decode("utf-8-sig")
        if suffix in {".html", ".htm"}:
            p = HTMLText()
            p.feed(text)
            text = "".join(p.parts)
        sections = sections_from_text(clean(text), Path(filename).stem)
    if not sections:
        raise ValueError(f"No extractable text in {filename}; scanned PDFs need OCR first")
    return sections

def fixed_split(text, size, overlap):
    return [text[i:i+size].strip() for i in range(0, len(text), size-overlap) if text[i:i+size].strip() and (i == 0 or i+overlap < len(text))]

def recursive_split(text, size, overlap):
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
            separators=["\n\n","\n",". "," ",""]).split_text(text)
    except ImportError:
        # Same boundary priority for the dependency-light test environment.
        out, start = [], 0
        while start < len(text):
            end = min(start+size,len(text))
            if end < len(text):
                for sep in ("\n\n","\n",". "," "):
                    at = text.rfind(sep,start+size//2,end)
                    if at >= 0:
                        end = at+len(sep)
                        break
            out.append(text[start:end].strip())
            if end == len(text):
                break
            start = max(start+1,end-overlap)
        return [x for x in out if x]

def semantic_split(text, size, overlap, providers):
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+",text) if x.strip()]
    if not sentences:
        return []
    vectors = providers.embed(sentences)
    groups, current, length = [], [], 0
    for i,sentence in enumerate(sentences):
        boundary = i>0 and cosine(vectors[i-1],vectors[i]) < 0.25
        if current and ((boundary and length>=size//3) or length+len(sentence)+1>size):
            groups.append(" ".join(current))
            current, length = [], 0
        current.append(sentence)
        length += len(sentence)+1
    if current:
        groups.append(" ".join(current))
    return [p for group in groups for p in (recursive_split(group,size,overlap) if len(group)>size else [group])]

def build_chunks(documents, strategy, settings, providers):
    candidates = []
    for name, sections in sorted(documents.items()):
        n = 0
        for section in sections:
            if strategy == "fixed":
                pieces = fixed_split(section.text, settings.chunk_size, settings.overlap)
            elif strategy == "recursive":
                pieces = recursive_split(section.text, settings.chunk_size, settings.overlap)
            elif strategy == "semantic":
                pieces = semantic_split(section.text,settings.chunk_size,settings.overlap,providers)
            else:
                raise ValueError("Unknown chunking strategy")
            for piece in pieces:
                ident = hashlib.sha256(f"{name}\0{strategy}\0{n}\0{piece}".encode()).hexdigest()[:24]
                candidates.append(Chunk(ident,name,section.heading,section.page,n,strategy,piece,[]))
                n += 1
    vectors = providers.embed([c.text for c in candidates])
    accepted, duplicates = [], []
    # Exact vector comparison is intentional for a bounded sample corpus.
    # Production-scale ingestion should use ANN candidate generation.
    for chunk, vector in zip(candidates,vectors,strict=True):
        chunk.embedding = vector
        # Identical text also catches zero-vector chunks.
        duplicate = next((other for other in accepted if other.text == chunk.text or cosine(other.embedding,vector)>settings.dedup_threshold), None)
        if duplicate:
            duplicates.append({"skipped":chunk.metadata(),"duplicate_of":duplicate.metadata()})
        else:
            accepted.append(chunk)
    return accepted, duplicates
