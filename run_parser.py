import os
import sys
import json
import time
import argparse
import logging
from src.parser import RecursiveLegalParser

# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("parser_run.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("legal_parser_runner")

def main():
    parser = argparse.ArgumentParser(description="Recursive Legal Act JSON to Flat JSONL Parser")
    parser.add_argument(
        "--input-dir", 
        default="annotatedCentralActs", 
        help="Path to folder containing deeply nested legal Act JSONs"
    )
    parser.add_argument(
        "--output-file", 
        default=os.path.join("output", "flattened_acts.jsonl"), 
        help="Path to save the full flattened JSONL output"
    )
    parser.add_argument(
        "--sample-file", 
        default=os.path.join("output", "sample_output.jsonl"), 
        help="Path to save a small sample of flattened chunks"
    )
    parser.add_argument(
        "--max-chars", 
        type=int, 
        default=1500, 
        help="Character length threshold to trigger recursive splitting of sections"
    )
    parser.add_argument(
        "--sample-size", 
        type=int, 
        default=5, 
        help="Number of Acts to include in the sample output file"
    )
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    # 1. Resolve paths
    input_dir = args.input_dir
    if not os.path.isabs(input_dir):
        input_dir = os.path.abspath(input_dir)
        
    output_file = args.output_file
    if not os.path.isabs(output_file):
        output_file = os.path.abspath(output_file)
        
    sample_file = args.sample_file
    if not os.path.isabs(sample_file):
        sample_file = os.path.abspath(sample_file)
        
    # Ensure output folder exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    os.makedirs(os.path.dirname(sample_file), exist_ok=True)
    
    logger.info(f"Starting Legal Parser Pipeline...")
    logger.info(f"Input Directory: {input_dir}")
    logger.info(f"Output File: {output_file}")
    logger.info(f"Sample File: {sample_file}")
    logger.info(f"Max character threshold for chunking: {args.max_chars}")
    
    # 2. Check input directory
    if not os.path.exists(input_dir):
        logger.error(f"Input directory does not exist: {input_dir}")
        sys.exit(1)
        
    json_files = [f for f in os.listdir(input_dir) if f.endswith(".json")]
    total_files = len(json_files)
    logger.info(f"Found {total_files} Act JSON files to process.")
    
    if total_files == 0:
        logger.warning("No JSON files found in the input directory. Exiting.")
        sys.exit(0)
        
    # Initialize parser
    legal_parser = RecursiveLegalParser(max_chars=args.max_chars)
    
    # 3. Stream processing
    success_count = 0
    fail_count = 0
    total_chunks = 0
    
    sample_chunks_dumped = 0
    sample_files_limit = args.sample_size
    
    try:
        with open(output_file, "w", encoding="utf-8") as out_f, \
             open(sample_file, "w", encoding="utf-8") as sample_f:
             
            for idx, json_file in enumerate(sorted(json_files), 1):
                filepath = os.path.join(input_dir, json_file)
                
                try:
                    chunks = legal_parser.parse_act(filepath)
                    
                    if not chunks:
                        # Sometimes some Acts might have empty lists due to formatting issues
                        logger.warning(f"No chunks extracted from: {json_file}")
                        
                    for chunk in chunks:
                        # Write streamingly to full JSONL
                        out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                        
                        # Save some sample chunks to the sample file
                        if success_count < sample_files_limit:
                            sample_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                            sample_chunks_dumped += 1
                            
                    total_chunks += len(chunks)
                    success_count += 1
                    
                except Exception as ex:
                    logger.error(f"Failed to process {json_file}: {ex}", exc_info=True)
                    fail_count += 1
                    
                # Progress logging
                if idx % 50 == 0 or idx == total_files:
                    elapsed = time.time() - start_time
                    logger.info(
                        f"Progress: [{idx}/{total_files}] files parsed. "
                        f"Success: {success_count}, Fail: {fail_count}, "
                        f"Total chunks: {total_chunks}. Elapsed: {elapsed:.2f}s"
                    )
                    
    except Exception as e:
        logger.critical(f"Pipeline encountered a critical error: {e}", exc_info=True)
        sys.exit(1)
        
    duration = time.time() - start_time
    logger.info("==================================================")
    logger.info("Pipeline Complete!")
    logger.info(f"Total processing time: {duration:.2f} seconds")
    logger.info(f"Total files: {total_files}")
    logger.info(f"Successfully processed: {success_count}")
    logger.info(f"Failed files: {fail_count}")
    logger.info(f"Total chunks written: {total_chunks}")
    logger.info(f"Average chunks per Act: {total_chunks / max(1, success_count):.2f}")
    logger.info(f"Sample chunks saved: {sample_chunks_dumped} in {args.sample_file}")
    logger.info("==================================================")

if __name__ == "__main__":
    main()
