import argparse
import os
import json
from typing import List, Dict, Any

from shape_detector import ShapeDetector
from batch_processor import BatchProcessor


def parse_args():
    parser = argparse.ArgumentParser(description='Shape Detection Program')
    parser.add_argument('--input', type=str, required=True,
                        help='Input directory containing images')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for results (default: None)')
    parser.add_argument('--pattern', type=str, default='*.jpg',
                        help='File pattern for images (default: *.jpg)')
    parser.add_argument('--parallel', action='store_true',
                        help='Use parallel processing')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of workers for parallel processing')
    parser.add_argument('--min-area', type=int, default=100,
                        help='Minimum contour area to consider (default: 100)')
    parser.add_argument('--epsilon', type=float, default=0.04,
                        help='Epsilon factor for contour approximation (default: 0.04)')
    return parser.parse_args()


def save_results(results: List[Dict[str, Any]], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    
    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    summary = {
        'total_images': len(results),
        'success_count': sum(1 for r in results if r['success']),
        'fail_count': sum(1 for r in results if not r['success']),
        'total_shapes': sum(r.get('shape_count', 0) for r in results if r['success']),
        'avg_time_ms': sum(r['processing_time_ms'] for r in results) / len(results) if results else 0
    }
    
    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {results_path}")
    print(f"Summary saved to {summary_path}")


def main():
    args = parse_args()
    
    print("=" * 50)
    print("Shape Detection Program")
    print("=" * 50)
    print(f"Input directory: {args.input}")
    print(f"File pattern: {args.pattern}")
    print(f"Parallel processing: {args.parallel}")
    if args.workers:
        print(f"Workers: {args.workers}")
    print(f"Min contour area: {args.min_area}")
    print(f"Epsilon factor: {args.epsilon}")
    print("=" * 50 + "\n")
    
    detector = ShapeDetector(
        min_contour_area=args.min_area,
        epsilon_factor=args.epsilon
    )
    
    processor = BatchProcessor(detector, num_workers=args.workers)
    
    if args.parallel:
        results = processor.process_directory_parallel(
            directory=args.input,
            file_pattern=args.pattern,
            show_progress=True
        )
    else:
        results = processor.process_directory(
            directory=args.input,
            file_pattern=args.pattern,
            show_progress=True
        )
    
    if args.output:
        save_results(results, args.output)
    
    print("\nProcessing complete!")
    return results


if __name__ == '__main__':
    main()
