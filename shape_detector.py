import cv2
import numpy as np
import os
import time
import glob
import sys
import multiprocessing as mp
from typing import List, Dict, Tuple, Any, Callable, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed


@dataclass
class ShapeResult:
    name: str
    confidence: float
    contour: np.ndarray
    center: Tuple[int, int]
    area: float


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


class ShapeDetector:
    SHAPE_TYPES = {
        'triangle': 3,
        'rectangle': 4,
        'square': 4,
        'pentagon': 5,
        'hexagon': 6,
        'circle': -1
    }

    def __init__(self, min_contour_area: int = 100, epsilon_factor: float = 0.04):
        self.min_contour_area = min_contour_area
        self.epsilon_factor = epsilon_factor

    def detect_shapes(self, image: np.ndarray) -> List[ShapeResult]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        results = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_contour_area:
                continue

            shape_name, confidence = self._classify_shape(contour, area)
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
            else:
                cX, cY = 0, 0

            result = ShapeResult(
                name=shape_name,
                confidence=confidence,
                contour=contour,
                center=(cX, cY),
                area=area
            )
            results.append(result)

        return results

    def _classify_shape(self, contour: np.ndarray, area: float) -> Tuple[str, float]:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, self.epsilon_factor * peri, True)
        vertices = len(approx)

        shape_name = "unknown"
        confidence = 0.5

        if vertices == 3:
            shape_name = "triangle"
            confidence = self._calculate_triangle_confidence(contour, area)
        elif vertices == 4:
            (x, y, w, h) = cv2.boundingRect(approx)
            ar = w / float(h)
            shape_name = "square" if 0.95 <= ar <= 1.05 else "rectangle"
            confidence = self._calculate_quadrilateral_confidence(contour, area, shape_name)
        elif vertices == 5:
            shape_name = "pentagon"
            confidence = self._calculate_polygon_confidence(contour, area, 5)
        elif vertices == 6:
            shape_name = "hexagon"
            confidence = self._calculate_polygon_confidence(contour, area, 6)
        else:
            shape_name, confidence = self._check_circle(contour, area)

        return shape_name, confidence

    def _calculate_triangle_confidence(self, contour: np.ndarray, area: float) -> float:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        
        if len(approx) == 3:
            area_ratio = area / cv2.contourArea(approx)
            return min(1.0, 0.8 + (area_ratio - 1.0) * 0.5)
        return 0.6

    def _calculate_quadrilateral_confidence(self, contour: np.ndarray, area: float, shape_type: str) -> float:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        
        if len(approx) == 4:
            area_ratio = area / cv2.contourArea(approx)
            if shape_type == "square":
                (x, y, w, h) = cv2.boundingRect(approx)
                ar = w / float(h)
                aspect_score = 1.0 - abs(ar - 1.0)
                return min(1.0, 0.7 + aspect_score * 0.3)
            return min(1.0, 0.8 + (area_ratio - 1.0) * 0.5)
        return 0.6

    def _calculate_polygon_confidence(self, contour: np.ndarray, area: float, expected_vertices: int) -> float:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        
        if len(approx) == expected_vertices:
            area_ratio = area / cv2.contourArea(approx)
            return min(1.0, 0.8 + (area_ratio - 1.0) * 0.5)
        return 0.5

    def _check_circle(self, contour: np.ndarray, area: float) -> Tuple[str, float]:
        (x, y), radius = cv2.minEnclosingCircle(contour)
        center = (int(x), int(y))
        radius = int(radius)
        
        circle_area = np.pi * (radius ** 2)
        area_ratio = area / circle_area
        
        if 0.7 <= area_ratio <= 1.3:
            return "circle", min(1.0, 0.6 + abs(1.0 - area_ratio) * -2.0)
        return "unknown", 0.3

    def draw_results(self, image: np.ndarray, results: List[ShapeResult]) -> np.ndarray:
        output = image.copy()
        for result in results:
            cv2.drawContours(output, [result.contour], -1, (0, 255, 0), 2)
            cv2.putText(output, f"{result.name}: {result.confidence:.2f}",
                       (result.center[0] - 40, result.center[1]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        return output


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
