import math

class DistanceCalculator:
    def __init__(self, focal_length=615, real_height=170):  # focal_length in pixels, real_height in cm
        self.focal_length = focal_length
        self.real_height = real_height

    def calculate_distance(self, box_height_pixels):
        if box_height_pixels == 0:
            return float('inf')
        distance = (self.real_height * self.focal_length) / box_height_pixels
        return distance / 100  # in meters

    def check_social_distance(self, boxes, threshold=2.0):  # threshold in meters
        violations = []
        centers = [(x + w/2, y + h/2) for x, y, w, h in boxes]
        for i in range(len(centers)):
            for j in range(i+1, len(centers)):
                dist_pixels = math.sqrt((centers[i][0] - centers[j][0])**2 + (centers[i][1] - centers[j][1])**2)
                # Approximate distance using average box height
                avg_height = (boxes[i][3] + boxes[j][3]) / 2
                dist_meters = self.calculate_distance(avg_height)
                if dist_meters < threshold:
                    violations.append((i, j, dist_meters))
        return violations