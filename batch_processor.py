import os
import time
import glob
import multiprocessing as mp
from typing import List, Dict, Any, Callable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import cv2
import numpy as np

from shape_detector import ShapeDetector, ShapeResult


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
        
        if show_progress:
            iterator = tqdm(image_paths, desc="Processing images")
        else:
            iterator = image_paths
        
        for image_path in iterator:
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
            
            if show_progress:
                futures_iter = tqdm(as_completed(futures), total=len(futures), desc="Processing images")
            else:
                futures_iter = as_completed(futures)
            
            for future in futures_iter:
                result = future.result()
                results.append(result)
                total_time_ms += result['processing_time_ms']
                
                if result['processing_time_ms'] > 100:
                    slow_images.append({
                        'path': result['path'],
                        'time_ms': result['processing_time_ms']
                    })
        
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
