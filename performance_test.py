import time
import os
import sys
import tempfile
from typing import List, Dict, Any
import numpy as np
import cv2

from shape_detector import ShapeDetector
from batch_processor import BatchProcessor


def generate_test_image(shape_type: str, size: int = 200) -> np.ndarray:
    image = np.ones((size, size, 3), dtype=np.uint8) * 255
    center = (size // 2, size // 2)
    color = (0, 0, 255)
    thickness = 2
    
    if shape_type == 'triangle':
        points = np.array([
            [center[0], center[1] - 60],
            [center[0] - 50, center[1] + 40],
            [center[0] + 50, center[1] + 40]
        ], dtype=np.int32)
        cv2.polylines(image, [points], True, color, thickness)
        cv2.fillPoly(image, [points], (200, 200, 200))
    
    elif shape_type == 'square':
        top_left = (center[0] - 50, center[1] - 50)
        bottom_right = (center[0] + 50, center[1] + 50)
        cv2.rectangle(image, top_left, bottom_right, color, thickness)
        cv2.rectangle(image, top_left, bottom_right, (200, 200, 200), -1)
    
    elif shape_type == 'rectangle':
        top_left = (center[0] - 60, center[1] - 40)
        bottom_right = (center[0] + 60, center[1] + 40)
        cv2.rectangle(image, top_left, bottom_right, color, thickness)
        cv2.rectangle(image, top_left, bottom_right, (200, 200, 200), -1)
    
    elif shape_type == 'circle':
        cv2.circle(image, center, 50, color, thickness)
        cv2.circle(image, center, 50, (200, 200, 200), -1)
    
    elif shape_type == 'pentagon':
        points = []
        for i in range(5):
            angle = i * 2 * np.pi / 5 - np.pi / 2
            x = int(center[0] + 60 * np.cos(angle))
            y = int(center[1] + 60 * np.sin(angle))
            points.append([x, y])
        points = np.array(points, dtype=np.int32)
        cv2.polylines(image, [points], True, color, thickness)
        cv2.fillPoly(image, [points], (200, 200, 200))
    
    elif shape_type == 'hexagon':
        points = []
        for i in range(6):
            angle = i * 2 * np.pi / 6
            x = int(center[0] + 60 * np.cos(angle))
            y = int(center[1] + 60 * np.sin(angle))
            points.append([x, y])
        points = np.array(points, dtype=np.int32)
        cv2.polylines(image, [points], True, color, thickness)
        cv2.fillPoly(image, [points], (200, 200, 200))
    
    return image


def test_single_image_performance(
    detector: ShapeDetector,
    num_runs: int = 100,
    image_size: int = 200
) -> Dict[str, Any]:
    print("\n" + "=" * 50)
    print("Single Image Performance Test")
    print("=" * 50)
    
    shapes = ['triangle', 'square', 'rectangle', 'circle', 'pentagon', 'hexagon']
    all_times = []
    
    for shape_type in shapes:
        image = generate_test_image(shape_type, image_size)
        
        shape_times = []
        for _ in range(num_runs):
            start_time = time.perf_counter()
            detector.detect_shapes(image)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            shape_times.append(elapsed_ms)
            all_times.append(elapsed_ms)
        
        avg_time = np.mean(shape_times)
        min_time = np.min(shape_times)
        max_time = np.max(shape_times)
        std_time = np.std(shape_times)
        
        print(f"\n{shape_type.capitalize()}:")
        print(f"  Average: {avg_time:.2f} ms")
        print(f"  Min: {min_time:.2f} ms")
        print(f"  Max: {max_time:.2f} ms")
        print(f"  Std: {std_time:.2f} ms")
        print(f"  Meets <100ms requirement: {'YES' if max_time < 100 else 'NO'}")
    
    overall_avg = np.mean(all_times)
    overall_max = np.max(all_times)
    overall_min = np.min(all_times)
    
    print("\n" + "-" * 50)
    print("Overall Statistics:")
    print(f"  Average: {overall_avg:.2f} ms")
    print(f"  Min: {overall_min:.2f} ms")
    print(f"  Max: {overall_max:.2f} ms")
    print(f"  All <100ms: {'YES' if overall_max < 100 else 'NO'}")
    print("=" * 50)
    
    return {
        'all_times': all_times,
        'average_ms': overall_avg,
        'max_ms': overall_max,
        'meets_requirement': overall_max < 100
    }


def test_batch_performance(
    detector: ShapeDetector,
    num_images: int = 1000,
    image_size: int = 200
) -> Dict[str, Any]:
    print("\n" + "=" * 50)
    print(f"Batch Performance Test ({num_images} images)")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        shapes = ['triangle', 'square', 'rectangle', 'circle', 'pentagon', 'hexagon']
        
        print(f"\nGenerating {num_images} test images...")
        for i in range(num_images):
            shape_type = shapes[i % len(shapes)]
            image = generate_test_image(shape_type, image_size)
            cv2.imwrite(os.path.join(temp_dir, f"test_{i:06d}.jpg"), image)
        
        processor = BatchProcessor(detector)
        
        print(f"\nProcessing {num_images} images (serial)...")
        start_time = time.perf_counter()
        results_serial = processor.process_directory(
            temp_dir,
            "*.jpg",
            show_progress=True
        )
        total_time_serial = (time.perf_counter() - start_time) * 1000
        
        print(f"\nProcessing {num_images} images (parallel)...")
        start_time = time.perf_counter()
        results_parallel = processor.process_directory_parallel(
            temp_dir,
            "*.jpg",
            show_progress=True
        )
        total_time_parallel = (time.perf_counter() - start_time) * 1000
        
        print("\n" + "-" * 50)
        print("Batch Processing Results:")
        print(f"  Serial total time: {total_time_serial:.2f} ms")
        print(f"  Serial per image: {total_time_serial/num_images:.2f} ms")
        print(f"  Parallel total time: {total_time_parallel:.2f} ms")
        print(f"  Parallel per image: {total_time_parallel/num_images:.2f} ms")
        print(f"  Speedup: {total_time_serial/total_time_parallel:.2f}x")
        print("=" * 50)
        
        return {
            'num_images': num_images,
            'serial_total_ms': total_time_serial,
            'serial_per_image_ms': total_time_serial / num_images,
            'parallel_total_ms': total_time_parallel,
            'parallel_per_image_ms': total_time_parallel / num_images,
            'speedup': total_time_serial / total_time_parallel
        }


def main():
    print("Shape Detection Performance Test Suite")
    print("=" * 50)
    
    detector = ShapeDetector(min_contour_area=100, epsilon_factor=0.04)
    
    single_result = test_single_image_performance(detector, num_runs=100)
    
    batch_result = test_batch_performance(detector, num_images=1000)
    
    print("\n" + "=" * 50)
    print("Performance Test Summary")
    print("=" * 50)
    print(f"Single image max time: {single_result['max_ms']:.2f} ms")
    print(f"Single image meets <100ms: {'YES' if single_result['meets_requirement'] else 'NO'}")
    print(f"Batch parallel speedup: {batch_result['speedup']:.2f}x")
    print(f"Estimated time for 10,000 images (parallel): {batch_result['parallel_total_ms'] * 10 / 1000:.2f} seconds")
    print("=" * 50)
    
    return single_result, batch_result


if __name__ == '__main__':
    main()
