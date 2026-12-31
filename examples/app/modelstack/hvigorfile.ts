// @ts-nocheck – Template file, only used when copied into a project directory
import { appTasks } from '@ohos/hvigor-ohos-plugin';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'fs';
import { join } from 'path';

// Keep the IDE and command-line builds in sync without touching unchanged resources.
const icons = join(__dirname, '../../../docs/assets/modelstack');
function stageIcons(directory: string, names: string[]) {
  const media = join(__dirname, directory, 'resources/base/media');
  mkdirSync(media, { recursive: true });
  for (const name of names) {
    const target = join(media, name);
    const data = readFileSync(join(icons, name));
    if (!existsSync(target) || !data.equals(readFileSync(target))) {
      writeFileSync(target, data);
    }
  }
}

const layers = ['background.png', 'foreground.png'];
stageIcons('AppScope', layers);
stageIcons('entry/src/main', [...layers, 'startIcon.png', 'brand_logo.png', 'brand_mark.png', 'ic_workbuddy.png']);

export default {
  system: appTasks /* Built-in plugin of Hvigor. It cannot be modified. */,
  plugins: [] /* Custom plugin to extend the functionality of Hvigor. */,
};
