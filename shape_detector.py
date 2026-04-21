import cv2
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class ShapeResult:
    name: str
    confidence: float
    contour: np.ndarray
    center: Tuple[int, int]
    area: float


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
