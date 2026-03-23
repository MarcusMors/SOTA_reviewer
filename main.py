#!/usr/bin/env python3
"""
Gesture & Sign Language Papers Collector

Dependencies:
    pip install requests pandas tqdm arxiv python-dateutil

Usage:
    python collect_papers.py
    python collect_papers.py --years 5 --max-results 200 --output-dir ./name_of_my_topic

Description:
    Automatically collects research papers related to hand gesture and sign language 
    recognition from arXiv. Builds a metadata dataset (CSV) and downloads PDFs.
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import arxiv
import pandas as pd
import requests
from dateutil.relativedelta import relativedelta
from tqdm import tqdm

# --- Configuration & Setup ---

DEFAULT_QUERIES = [
    '"pose estimation"',
    '"human pose estimation"',
    '"BlazePose"',
    '"MediaPipe Pose"',
    '"real-time pose estimation"',
    '"lightweight pose estimation"',
    '"keypoint detection" AND pose',
    '"skeleton tracking"',
    '"vision transformer" AND "pose estimation"'
]

def setup_logger(log_dir: Path) -> logging.Logger:
    """Configures the logger to output to both console and file."""
    logger = logging.getLogger("PapersCollector")
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    # File handler
    fh = logging.FileHandler(log_dir / "collection.log")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)
        
    return logger

# --- Core Functions ---

def filter_last_5_years(publication_date: datetime, years: int) -> bool:
    """Checks if the publication date is within the specified number of years."""
    cutoff_date = datetime.now(timezone.utc) - relativedelta(years=years)
    return publication_date >= cutoff_date

def search_arxiv(queries: list, max_results: int, years: int, logger: logging.Logger) -> list:
    """Queries arXiv API and yields filtered paper metadata."""
    papers_data = {}
    client = arxiv.Client(
        page_size=100,
        delay_seconds=3,
        num_retries=3
    )
    
    logger.info(f"Starting arXiv search for {len(queries)} queries.")
    
    for query in queries:
        logger.info(f"Querying: {query}")
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending
        )
        
        try:
            results = list(client.results(search))
        except Exception as e:
            logger.error(f"Error searching for query '{query}': {e}")
            continue
            
        added_for_query = 0
        for result in tqdm(results, desc=f"Processing '{query}'", unit="paper", leave=False):
            if not filter_last_5_years(result.published, years):
                continue
                
            arxiv_id = result.get_short_id()
            
            # Deduplication
            if arxiv_id in papers_data:
                # Append query source if already exists
                if query not in papers_data[arxiv_id]['query_source']:
                    papers_data[arxiv_id]['query_source'] += f"; {query}"
                continue
                
            # Construct metadata
            hf_url = f"https://huggingface.co/papers/{arxiv_id.split('v')[0]}"
            authors = ", ".join([author.name for author in result.authors])
            
            papers_data[arxiv_id] = {
                "paper_title": result.title.replace('\n', ' '),
                "arxiv_id": arxiv_id,
                "huggingface_url": hf_url,
                "pdf_url": result.pdf_url,
                "file_path": "", # Will be populated during download
                "authors": authors,
                "abstract": result.summary.replace('\n', ' '),
                "publication_date": result.published.strftime("%Y-%m-%d %H:%M:%S"),
                "primary_category": result.primary_category,
                "query_source": query
            }
            added_for_query += 1
            
        logger.info(f"Found {added_for_query} recent unique papers for query '{query}'.")

    return list(papers_data.values())

def download_pdf(url: str, save_path: Path, logger: logging.Logger, retries: int = 3, timeout: int = 15) -> bool:
    """Downloads a PDF from a URL with retry logic and progress tracking."""
    if save_path.exists():
        return True # Skip if already downloaded
        
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, stream=True, timeout=timeout)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(save_path, 'wb') as file, tqdm(
                desc=save_path.name,
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
                leave=False
            ) as bar:
                for data in response.iter_content(chunk_size=1024):
                    size = file.write(data)
                    bar.update(size)
            return True
            
        except requests.exceptions.RequestException as e:
            logger.warning(f"Attempt {attempt}/{retries} failed for {url}: {e}")
            if save_path.exists():
                save_path.unlink() # Clean up partial downloads
            time.sleep(2 * attempt) # Exponential backoff
            
    logger.error(f"Failed to download {url} after {retries} attempts.")
    return False

def build_dataframe(papers: list) -> pd.DataFrame:
    """Converts the list of paper dictionaries into a pandas DataFrame."""
    columns = [
        "paper_title", "arxiv_id", "huggingface_url", "pdf_url", 
        "file_path", "authors", "abstract", "publication_date", 
        "primary_category", "query_source"
    ]
    df = pd.DataFrame(papers, columns=columns)
    return df

def save_dataset(df: pd.DataFrame, output_path: Path, logger: logging.Logger):
    """Saves the DataFrame to a CSV file."""
    df.to_csv(output_path, index=False, encoding='utf-8')
    logger.info(f"Dataset saved successfully to {output_path}")

# --- Main Flow ---

def main():
    parser = argparse.ArgumentParser(description="Collect gesture recognition papers from arXiv.")
    parser.add_argument("--max-results", type=int, default=200, help="Maximum results per query.")
    parser.add_argument("--output-dir", type=str, default="SOTA_review_pose_estimation_papers_collector", help="Base output directory.")
    parser.add_argument("--years", type=int, default=5, help="Number of recent years to filter by.")
    args = parser.parse_args()

    # Create directory structure
    base_dir = Path(args.output_dir)
    data_dir = base_dir / "data"
    pdfs_dir = data_dir / "pdfs"
    logs_dir = base_dir / "logs"
    
    for directory in [pdfs_dir, logs_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # Initialize Logger
    logger = setup_logger(logs_dir)
    logger.info(f"Initializing collection. Max results/query: {args.max_results}, Years: {args.years}")
    logger.info(f"Output directory: {base_dir.absolute()}")

    # 1. Search and Filter
    papers = search_arxiv(DEFAULT_QUERIES, args.max_results, args.years, logger)
    
    if not papers:
        logger.warning("No papers found matching the criteria. Exiting.")
        sys.exit(0)
        
    logger.info(f"Total unique papers found: {len(papers)}")

    # 2. Download PDFs
    logger.info("Starting PDF downloads...")
    successful_downloads = 0
    
    # Outer progress bar for all papers
    for paper in tqdm(papers, desc="Overall Progress", unit="paper"):
        arxiv_id = paper['arxiv_id']
        # Convert arxiv_id format like '2104.12345v1' to a safe filename
        safe_filename = f"{arxiv_id.replace('/', '_')}.pdf"
        save_path = pdfs_dir / safe_filename
        pdf_url = paper['pdf_url']
        
        # Ensure it's a direct pdf link (append .pdf if needed, though arxiv lib usually handles this)
        if not pdf_url.endswith('.pdf'):
            pdf_url += '.pdf'

        success = download_pdf(pdf_url, save_path, logger)
        if success:
            # Save relative path for cross-platform compatibility
            paper['file_path'] = os.path.join("data", "pdfs", safe_filename)
            successful_downloads += 1
            
        # Respect arXiv rate limits
        time.sleep(3)

    logger.info(f"Downloaded {successful_downloads}/{len(papers)} PDFs successfully.")

    # 3 & 4. Build and Save Dataset
    df = build_dataframe(papers)
    csv_path = data_dir / "papers_dataset.csv"
    save_dataset(df, csv_path, logger)
    
    logger.info("Collection process completed.")

if __name__ == "__main__":
    main()
