"""Discover official tests and executable example targets, never support claims."""
GROUP_TITLES = {
    'tests': {'zh': '官方测试', 'en': 'Official tests'},
    'examples': {'zh': '官方示例', 'en': 'Official examples'},
}


def discover(catalog, paths):
    paths = set(paths)
    rows = []
    for group, key in [('tests', 'official_test_files'), ('examples', 'runnable_examples')]:
        for source in sorted(set(catalog[key])):
            if source not in paths:
                raise ValueError('Execution target missing from pinned source tree: ' + source)
            rows.append(dict(id='official:' + group + ':' + source,
                             group=group, category='official_' + group,
                             description_zh=source, description_en=source, sources=[source]))
    return rows
