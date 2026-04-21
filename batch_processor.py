import os
import time
import glob
import sys
import multiprocessing as mp
from typing import List, Dict, Any, Callable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np

from shape_detector import ShapeDetector, ShapeResult


class SimpleProgress:
    def __init__(self, total: int, desc: str = "Processing"):
        self.total = total
        self.desc = desc
        self.current = 0
        self._print_progress()

    def update(self, n: int = 1):
        self.current += n
        self._print_progress()

    def _print_progress(self):
        percent = (self.current / self.total) * 100
        bar_length = 30
        filled_length = int(bar_length * self.current // self.total)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)
        sys.stdout.write(f'\r{self.desc}: |{bar}| {percent:.1f}% ({self.current}/{self.total})')
        sys.stdout.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        print()


class BatchProcessor:
    def __init__(self, detector: ShapeDetector, num_workers: Optional[int] = None):
        self.detector = detector
        self.num_workers = num_workers or mp.cpu_count()

    def process_single_image(self, image_path: str) -> Dict[str, Any]:
        start_time = time.perf_counter()
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                return {
                    'path': image_path,
                    'success': False,
                    'error': 'Failed to read image',
                    'processing_time_ms': (time.perf_counter() - start_time) * 1000
                }
            
            results = self.detector.detect_shapes(image)
            
            shapes = [
                {
                    'name': r.name,
                    'confidence': r.confidence,
                    'center': r.center,
                    'area': r.area
                }
                for r in results
            ]
            
            processing_time_ms = (time.perf_counter() - start_time) * 1000
            
            return {
                'path': image_path,
                'success': True,
                'shapes': shapes,
                'shape_count': len(results),
                'processing_time_ms': processing_time_ms
            }
        except Exception as e:
            return {
                'path': image_path,
                'success': False,
                'error': str(e),
                'processing_time_ms': (time.perf_counter() - start_time) * 1000
            }

    def process_directory(
        self,
        directory: str,
        file_pattern: str = "*.jpg",
        show_progress: bool = True,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> List[Dict[str, Any]]:
        image_paths = glob.glob(os.path.join(directory, file_pattern))
        
        if not image_paths:
            print(f"No images found in {directory} with pattern {file_pattern}")
            return []
        
        results = []
        total_time_ms = 0
        slow_images = []
        
        progress = SimpleProgress(len(image_paths), desc="Processing images") if show_progress else None
        
        for image_path in image_paths:
            result = self.process_single_image(image_path)
            results.append(result)
            total_time_ms += result['processing_time_ms']
            
            if result['processing_time_ms'] > 100:
                slow_images.append({
                    'path': result['path'],
                    'time_ms': result['processing_time_ms']
                })
            
            if callback:
                callback(result)
            
            if progress:
                progress.update()
        
        if progress:
            progress.__exit__(None, None, None)
        
        self._print_statistics(results, total_time_ms, slow_images)
        
        return results

    def process_directory_parallel(
        self,
        directory: str,
        file_pattern: str = "*.jpg",
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        image_paths = glob.glob(os.path.join(directory, file_pattern))
        
        if not image_paths:
            print(f"No images found in {directory} with pattern {file_pattern}")
            return []
        
        results = []
        total_time_ms = 0
        slow_images = []
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(self.process_single_image, path): path
                for path in image_paths
            }
            
            progress = SimpleProgress(len(futures), desc="Processing images") if show_progress else None
            
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                total_time_ms += result['processing_time_ms']
                
                if result['processing_time_ms'] > 100:
                    slow_images.append({
                        'path': result['path'],
                        'time_ms': result['processing_time_ms']
                    })
                
                if progress:
                    progress.update()
        
        if progress:
            progress.__exit__(None, None, None)
        
        self._print_statistics(results, total_time_ms, slow_images)
        
        return results

    def _print_statistics(
        self,
        results: List[Dict[str, Any]],
        total_time_ms: float,
        slow_images: List[Dict[str, Any]]
    ) -> None:
        success_count = sum(1 for r in results if r['success'])
        fail_count = len(results) - success_count
        total_shapes = sum(r.get('shape_count', 0) for r in results if r['success'])
        
        avg_time_ms = total_time_ms / len(results) if results else 0
        slow_count = len(slow_images)
        
        print("\n" + "=" * 50)
        print("Processing Statistics:")
        print("=" * 50)
        print(f"Total images: {len(results)}")
        print(f"Successfully processed: {success_count}")
        print(f"Failed: {fail_count}")
        print(f"Total shapes detected: {total_shapes}")
        print(f"Average processing time: {avg_time_ms:.2f} ms")
        print(f"Images over 100ms: {slow_count} ({slow_count/len(results)*100:.2f}%)")
        
        if slow_images:
            print("\nSlow images (first 10):")
            for i, img in enumerate(slow_images[:10]):
                print(f"  {i+1}. {img['path']}: {img['time_ms']:.2f} ms")
        
        print("=" * 50)
