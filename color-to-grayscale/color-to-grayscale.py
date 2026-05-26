def color_to_grayscale(image):
    """
    Convert an RGB image to grayscale using luminance weights.
    """
    # Write code here
    out = []
    for row in image:
        new_row = []
        for pixel in row:
            new_row.append(0.299*pixel[0] + 0.587*pixel[1] + 0.114*pixel[2])
        out.append(new_row)
    return out
            
        
        