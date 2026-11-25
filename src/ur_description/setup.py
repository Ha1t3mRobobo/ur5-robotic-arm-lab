from setuptools import setup
import os
from glob import glob

package_name = 'ur_description'

# Helper function to crawl subdirectories and install files preserving directory structure
def package_files(directory):
    paths = []
    for (path, directories, filenames) in os.walk(directory):
        for filename in filenames:
            paths.append(os.path.join(path, filename))
    return paths

# Automatically generate (destination_path, [files]) entries for all mesh subfolders
mesh_files = []
for root, _, files in os.walk('meshes'):
    if files:
        dest_dir = os.path.join('share', package_name, root)
        file_paths = [os.path.join(root, f) for f in files]
        mesh_files.append((dest_dir, file_paths))

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ] + mesh_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='author',
    maintainer_email='todo@todo.com',
    description='The ' + package_name + ' package',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
        ],
    },
)