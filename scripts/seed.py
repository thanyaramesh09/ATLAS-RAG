from pathlib import Path
import argparse
from rag.config import Settings
from rag.store import Store
from rag.ingestion import SUPPORTED

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--strategy",choices=["fixed","recursive","semantic"],default="recursive")
    parser.add_argument("--api",help="Ingest into a running API instead of writing directly to its database")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]/"sample_docs"
    files=[(p.name,p.read_bytes()) for p in root.iterdir() if p.suffix in SUPPORTED]
    if args.api:
        import httpx,os
        from dotenv import load_dotenv
        load_dotenv()
        token=os.getenv("API_TOKEN","")
        response=httpx.post(args.api.rstrip("/")+"/v1/ingest",
            files=[("files",(name,raw)) for name,raw in files],
            data={"strategy":args.strategy},
            headers={"Authorization":f"Bearer {token}"} if token else {},timeout=300)
        response.raise_for_status()
        print(response.json())
    else:
        print(Store(Settings()).update(files,args.strategy))

if __name__=="__main__":
    main()
