const status = document.querySelector('#status');
try {
    const [gs, cams] = await Promise.all([
        import('https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d@0.4.7/build/gaussian-splats-3d.module.js'),
        fetch('./gaussians/cameras.json').then(r => r.json())
    ]);
    const {position, rotation} = cams[0];
    const viewer = new gs.Viewer({
        cameraUp: rotation.map(row => -row[1]),
        initialCameraPosition: [...position],
        initialCameraLookAt: rotation.map((row,i) => position[i] + row[2]),
        sharedMemoryForWorkers: false,
        sphericalHarmonicsDegree: 2
    });
    await viewer.addSplatScene('./gaussians/point_cloud/iteration_7000/point_cloud.ply');
    viewer.start();
    window.roomViewer = viewer;
    status.remove();
    window.dispatchEvent(new Event('room-ready'));
} catch (err) {
    status.textContent = '场景加载失败，请检查网络和文件路径。' + err.message;
    console.error(err);
}
