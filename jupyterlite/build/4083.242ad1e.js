"use strict";(self.rspackChunk_JUPYTERLAB_CORE_OUTPUT=self.rspackChunk_JUPYTERLAB_CORE_OUTPUT||[]).push([[4083],{98384(e,t,n){var r=n(34942),o=n.n(r),a=n(60278),s=(n.n(a))()(o());s.push([e.id,`/*-----------------------------------------------------------------------------
| Copyright (c) Jupyter Development Team.
| Distributed under the terms of the Modified BSD License.
|----------------------------------------------------------------------------*/

.jp-ClearData-dialog {
  min-width: 400px;
}

.jp-ClearData-container {
  padding: 10px 0;
}

.jp-ClearData-option {
  display: flex;
  align-items: center;
  margin: 12px 0;
}

.jp-ClearData-option label {
  margin-left: 8px;
  cursor: pointer;
}

/* Enhanced warning styles */
.jp-ClearData-warning-box {
  display: flex;
  background-color: var(--jp-warn-color1);
  border: 1px solid var(--jp-warn-color1);
  border-radius: 4px;
  padding: 12px;
  margin: 0 0 16px 0;
  align-items: flex-start;
}

.jp-ClearData-warning-icon {
  font-size: 24px;
  margin-right: 12px;
  flex-shrink: 0;
  color: var(--jp-warn-color0);
}

.jp-ClearData-warning-text {
  flex: 1;
  color: var(--md-grey-900);
}

.jp-ClearData-warning-title {
  font-weight: bold;
  display: block;
  margin-bottom: 8px;
}

.jp-ClearData-warning-text ul {
  margin: 8px 0 4px 0;
  padding-left: 24px;
}

.jp-ClearData-warning-text p {
  margin: 4px 0;
}

.jp-ClearData-reload-notice {
  margin-top: 16px;
  color: var(--jp-ui-font-color2);
  font-size: 0.9em;
}

.jp-ClearData-unavailable {
  color: var(--jp-ui-font-color2);
  font-style: italic;
}

/* About dialog version list */
.jp-About-versionList {
  list-style: none;
  padding: 0;
  margin: 4px 0 0;
  font-size: 0.85em;
  color: var(--jp-ui-font-color2);
}
`,"",{version:3,sources:["webpack://./../packages/application-extension/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E;;AAE9E;EACE,gBAAgB;AAClB;;AAEA;EACE,eAAe;AACjB;;AAEA;EACE,aAAa;EACb,mBAAmB;EACnB,cAAc;AAChB;;AAEA;EACE,gBAAgB;EAChB,eAAe;AACjB;;AAEA,4BAA4B;AAC5B;EACE,aAAa;EACb,uCAAuC;EACvC,uCAAuC;EACvC,kBAAkB;EAClB,aAAa;EACb,kBAAkB;EAClB,uBAAuB;AACzB;;AAEA;EACE,eAAe;EACf,kBAAkB;EAClB,cAAc;EACd,4BAA4B;AAC9B;;AAEA;EACE,OAAO;EACP,yBAAyB;AAC3B;;AAEA;EACE,iBAAiB;EACjB,cAAc;EACd,kBAAkB;AACpB;;AAEA;EACE,mBAAmB;EACnB,kBAAkB;AACpB;;AAEA;EACE,aAAa;AACf;;AAEA;EACE,gBAAgB;EAChB,+BAA+B;EAC/B,gBAAgB;AAClB;;AAEA;EACE,+BAA+B;EAC/B,kBAAkB;AACpB;;AAEA,8BAA8B;AAC9B;EACE,gBAAgB;EAChB,UAAU;EACV,eAAe;EACf,iBAAiB;EACjB,+BAA+B;AACjC",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n\n.jp-ClearData-dialog {\n  min-width: 400px;\n}\n\n.jp-ClearData-container {\n  padding: 10px 0;\n}\n\n.jp-ClearData-option {\n  display: flex;\n  align-items: center;\n  margin: 12px 0;\n}\n\n.jp-ClearData-option label {\n  margin-left: 8px;\n  cursor: pointer;\n}\n\n/* Enhanced warning styles */\n.jp-ClearData-warning-box {\n  display: flex;\n  background-color: var(--jp-warn-color1);\n  border: 1px solid var(--jp-warn-color1);\n  border-radius: 4px;\n  padding: 12px;\n  margin: 0 0 16px 0;\n  align-items: flex-start;\n}\n\n.jp-ClearData-warning-icon {\n  font-size: 24px;\n  margin-right: 12px;\n  flex-shrink: 0;\n  color: var(--jp-warn-color0);\n}\n\n.jp-ClearData-warning-text {\n  flex: 1;\n  color: var(--md-grey-900);\n}\n\n.jp-ClearData-warning-title {\n  font-weight: bold;\n  display: block;\n  margin-bottom: 8px;\n}\n\n.jp-ClearData-warning-text ul {\n  margin: 8px 0 4px 0;\n  padding-left: 24px;\n}\n\n.jp-ClearData-warning-text p {\n  margin: 4px 0;\n}\n\n.jp-ClearData-reload-notice {\n  margin-top: 16px;\n  color: var(--jp-ui-font-color2);\n  font-size: 0.9em;\n}\n\n.jp-ClearData-unavailable {\n  color: var(--jp-ui-font-color2);\n  font-style: italic;\n}\n\n/* About dialog version list */\n.jp-About-versionList {\n  list-style: none;\n  padding: 0;\n  margin: 4px 0 0;\n  font-size: 0.85em;\n  color: var(--jp-ui-font-color2);\n}\n"],sourceRoot:""}]),n.d(t,{},{A:s})},5296(e,t,n){var r=n(34942),o=n.n(r),a=n(60278),s=(n.n(a))()(o());s.push([e.id,`/*-----------------------------------------------------------------------------
| Copyright (c) Jupyter Development Team.
| Distributed under the terms of the Modified BSD License.
|----------------------------------------------------------------------------*/

body {
  margin: 0;
  padding: 0;
  background: var(--jp-layout-color2);
}

#main {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
}

#single-widget-panel {
  height: 100%;
}
`,"",{version:3,sources:["webpack://./../packages/application/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E;;AAE9E;EACE,SAAS;EACT,UAAU;EACV,mCAAmC;AACrC;;AAEA;EACE,kBAAkB;EAClB,MAAM;EACN,OAAO;EACP,QAAQ;EACR,SAAS;AACX;;AAEA;EACE,YAAY;AACd",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n\nbody {\n  margin: 0;\n  padding: 0;\n  background: var(--jp-layout-color2);\n}\n\n#main {\n  position: absolute;\n  top: 0;\n  left: 0;\n  right: 0;\n  bottom: 0;\n}\n\n#single-widget-panel {\n  height: 100%;\n}\n"],sourceRoot:""}]),n.d(t,{},{A:s})},29396(e,t,n){var r=n(34942),o=n.n(r),a=n(60278),s=(n.n(a))()(o());s.push([e.id,`/*-----------------------------------------------------------------------------
| Copyright (c) Jupyter Development Team.
| Distributed under the terms of the Modified BSD License.
|----------------------------------------------------------------------------*/

.jp-KernelStatus {
  display: flex;
  align-items: center;
  justify-content: center;
}

.jp-KernelStatus-icon-container {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
}

.jp-KernelStatus-spinner,
.jp-KernelStatus-success,
.jp-KernelStatus-error,
.jp-KernelStatus-none,
.jp-KernelStatus svg {
  width: 16px;
  height: 16px;
}

/* Loading state */
.jp-KernelStatus-spinner {
  transform-origin: center;
  animation: spin 1s linear infinite;
  color: var(--jp-brand-color1);
}

.jp-KernelStatus-spinner-track {
  opacity: 0.25;
}

.jp-KernelStatus-spinner-path {
  opacity: 0.75;
}

@keyframes spin {
  from {
    transform: rotate(0deg);
  }
  to {
    transform: rotate(360deg);
  }
}

/* Success state */
.jp-KernelStatus-success {
  color: var(--jp-success-color1);
}

/* Error state */
.jp-KernelStatus-error {
  color: var(--jp-error-color1);
}

/* No kernel state (e.g. after a shutdown) uses JupyterLab's circleEmptyIcon,
   which is already a muted, theme-aware ring (via its \`jp-icon3\` class), so no
   color override is needed here. */

/* Busy state */
.jp-KernelStatus-busy {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 2px;
}

.jp-KernelStatus-busy-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background-color: var(--jp-brand-color1);
  animation: pulse 1.4s infinite ease-in-out;
}

.jp-KernelStatus-busy-dot:nth-child(1) {
  animation-delay: -0.32s;
}

.jp-KernelStatus-busy-dot:nth-child(2) {
  animation-delay: -0.16s;
}

.jp-KernelStatus .jp-KernelStatus-busy-dot {
  width: 4px;
  height: 4px;
}

@keyframes pulse {
  0%,
  80%,
  100% {
    transform: scale(0);
    opacity: 0.5;
  }
  40% {
    transform: scale(1);
    opacity: 1;
  }
}

.jp-KernelStatus-idle .jp-KernelStatus-text {
  color: var(--jp-success-color1);
}

.jp-KernelStatus-busy .jp-KernelStatus-text {
  color: var(--jp-brand-color1);
}

.jp-KernelStatus-error .jp-KernelStatus-text {
  color: var(--jp-error-color1);
}

.jp-KernelStatus-widget {
  padding: 2px 8px;
  height: 24px;
}
`,"",{version:3,sources:["webpack://./../packages/apputils-extension/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E;;AAE9E;EACE,aAAa;EACb,mBAAmB;EACnB,uBAAuB;AACzB;;AAEA;EACE,kBAAkB;EAClB,aAAa;EACb,mBAAmB;EACnB,uBAAuB;AACzB;;AAEA;;;;;EAKE,WAAW;EACX,YAAY;AACd;;AAEA,kBAAkB;AAClB;EACE,wBAAwB;EACxB,kCAAkC;EAClC,6BAA6B;AAC/B;;AAEA;EACE,aAAa;AACf;;AAEA;EACE,aAAa;AACf;;AAEA;EACE;IACE,uBAAuB;EACzB;EACA;IACE,yBAAyB;EAC3B;AACF;;AAEA,kBAAkB;AAClB;EACE,+BAA+B;AACjC;;AAEA,gBAAgB;AAChB;EACE,6BAA6B;AAC/B;;AAEA;;mCAEmC;;AAEnC,eAAe;AACf;EACE,aAAa;EACb,mBAAmB;EACnB,uBAAuB;EACvB,QAAQ;AACV;;AAEA;EACE,UAAU;EACV,WAAW;EACX,kBAAkB;EAClB,wCAAwC;EACxC,0CAA0C;AAC5C;;AAEA;EACE,uBAAuB;AACzB;;AAEA;EACE,uBAAuB;AACzB;;AAEA;EACE,UAAU;EACV,WAAW;AACb;;AAEA;EACE;;;IAGE,mBAAmB;IACnB,YAAY;EACd;EACA;IACE,mBAAmB;IACnB,UAAU;EACZ;AACF;;AAEA;EACE,+BAA+B;AACjC;;AAEA;EACE,6BAA6B;AAC/B;;AAEA;EACE,6BAA6B;AAC/B;;AAEA;EACE,gBAAgB;EAChB,YAAY;AACd",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n\n.jp-KernelStatus {\n  display: flex;\n  align-items: center;\n  justify-content: center;\n}\n\n.jp-KernelStatus-icon-container {\n  position: relative;\n  display: flex;\n  align-items: center;\n  justify-content: center;\n}\n\n.jp-KernelStatus-spinner,\n.jp-KernelStatus-success,\n.jp-KernelStatus-error,\n.jp-KernelStatus-none,\n.jp-KernelStatus svg {\n  width: 16px;\n  height: 16px;\n}\n\n/* Loading state */\n.jp-KernelStatus-spinner {\n  transform-origin: center;\n  animation: spin 1s linear infinite;\n  color: var(--jp-brand-color1);\n}\n\n.jp-KernelStatus-spinner-track {\n  opacity: 0.25;\n}\n\n.jp-KernelStatus-spinner-path {\n  opacity: 0.75;\n}\n\n@keyframes spin {\n  from {\n    transform: rotate(0deg);\n  }\n  to {\n    transform: rotate(360deg);\n  }\n}\n\n/* Success state */\n.jp-KernelStatus-success {\n  color: var(--jp-success-color1);\n}\n\n/* Error state */\n.jp-KernelStatus-error {\n  color: var(--jp-error-color1);\n}\n\n/* No kernel state (e.g. after a shutdown) uses JupyterLab's circleEmptyIcon,\n   which is already a muted, theme-aware ring (via its `jp-icon3` class), so no\n   color override is needed here. */\n\n/* Busy state */\n.jp-KernelStatus-busy {\n  display: flex;\n  align-items: center;\n  justify-content: center;\n  gap: 2px;\n}\n\n.jp-KernelStatus-busy-dot {\n  width: 6px;\n  height: 6px;\n  border-radius: 50%;\n  background-color: var(--jp-brand-color1);\n  animation: pulse 1.4s infinite ease-in-out;\n}\n\n.jp-KernelStatus-busy-dot:nth-child(1) {\n  animation-delay: -0.32s;\n}\n\n.jp-KernelStatus-busy-dot:nth-child(2) {\n  animation-delay: -0.16s;\n}\n\n.jp-KernelStatus .jp-KernelStatus-busy-dot {\n  width: 4px;\n  height: 4px;\n}\n\n@keyframes pulse {\n  0%,\n  80%,\n  100% {\n    transform: scale(0);\n    opacity: 0.5;\n  }\n  40% {\n    transform: scale(1);\n    opacity: 1;\n  }\n}\n\n.jp-KernelStatus-idle .jp-KernelStatus-text {\n  color: var(--jp-success-color1);\n}\n\n.jp-KernelStatus-busy .jp-KernelStatus-text {\n  color: var(--jp-brand-color1);\n}\n\n.jp-KernelStatus-error .jp-KernelStatus-text {\n  color: var(--jp-error-color1);\n}\n\n.jp-KernelStatus-widget {\n  padding: 2px 8px;\n  height: 24px;\n}\n"],sourceRoot:""}]),n.d(t,{},{A:s})},95996(e,t,n){var r=n(34942),o=n.n(r),a=n(60278),s=(n.n(a))()(o());s.push([e.id,`/*-----------------------------------------------------------------------------
| Copyright (c) Jupyter Development Team.
| Distributed under the terms of the Modified BSD License.
|----------------------------------------------------------------------------*/
`,"",{version:3,sources:["webpack://./../packages/apputils/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n"],sourceRoot:""}]),n.d(t,{},{A:s})},80065(e,t,n){var r=n(34942),o=n.n(r),a=n(60278),s=(n.n(a))()(o());s.push([e.id,`/*-----------------------------------------------------------------------------
| Copyright (c) Jupyter Development Team.
| Distributed under the terms of the Modified BSD License.
|----------------------------------------------------------------------------*/

.jp-CodeConsole-promptCell .jp-InputPrompt {
  margin-right: 10px;
}

.jp-CodeConsole-input .jp-InputCollapser {
  display: none;
}

.jp-InputArea {
  flex-direction: row;
}

.jp-InputArea-editor,
.jp-OutputArea-child .jp-OutputArea-output {
  margin-left: unset;
}

.jp-OutputArea-child {
  flex-direction: row;
}

.jp-MainAreaWidget {
  height: 100%;
}
`,"",{version:3,sources:["webpack://./../packages/repl-extension/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E;;AAE9E;EACE,kBAAkB;AACpB;;AAEA;EACE,aAAa;AACf;;AAEA;EACE,mBAAmB;AACrB;;AAEA;;EAEE,kBAAkB;AACpB;;AAEA;EACE,mBAAmB;AACrB;;AAEA;EACE,YAAY;AACd",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n\n.jp-CodeConsole-promptCell .jp-InputPrompt {\n  margin-right: 10px;\n}\n\n.jp-CodeConsole-input .jp-InputCollapser {\n  display: none;\n}\n\n.jp-InputArea {\n  flex-direction: row;\n}\n\n.jp-InputArea-editor,\n.jp-OutputArea-child .jp-OutputArea-output {\n  margin-left: unset;\n}\n\n.jp-OutputArea-child {\n  flex-direction: row;\n}\n\n.jp-MainAreaWidget {\n  height: 100%;\n}\n"],sourceRoot:""}]),n.d(t,{},{A:s})},52830(e,t,n){n.d(t,{main:()=>T});var r=n(33657),o=n(65080),a=n(28949),s=n(84071),i=n(76409);n(19894),n(89277),n(59344),n(14640),n(2645),n(66156),n(48175),n(58119),n(71670),n(66029),n(69471),n(98419),n(39601),n(63562),n(91749),n(738),n(93992),n(43684),n(313),n(41315),n(28114),n(52400);var l=n(95292),p=n.n(l),A=n(49893),u=n.n(A),c=n(9383),d=n.n(c),h=n(56884),y=n.n(h),j=n(99088),f=n.n(j),m=n(27997),C=n.n(m),E=n(98384),g={};g.styleTagTransform=C(),g.setAttributes=y(),g.insert=d().bind(null,"head"),g.domAPI=u(),g.insertStyleElement=f(),p()(E.A,g),E.A&&E.A.locals&&E.A.locals;var x=n(95996),b={};b.styleTagTransform=C(),b.setAttributes=y(),b.insert=d().bind(null,"head"),b.domAPI=u(),b.insertStyleElement=f(),p()(x.A,b),x.A&&x.A.locals&&x.A.locals;var B=n(29396),_={};_.styleTagTransform=C(),_.setAttributes=y(),_.insert=d().bind(null,"head"),_.domAPI=u(),_.insertStyleElement=f(),p()(B.A,_),B.A&&B.A.locals&&B.A.locals,n(50595);var v=n(5296),w={};w.styleTagTransform=C(),w.setAttributes=y(),w.insert=d().bind(null,"head"),w.domAPI=u(),w.insertStyleElement=f(),p()(v.A,w),v.A&&v.A.locals&&v.A.locals;var S=n(80065),k={};k.styleTagTransform=C(),k.setAttributes=y(),k.insert=d().bind(null,"head"),k.domAPI=u(),k.insertStyleElement=f(),p()(S.A,k),S.A&&S.A.locals&&S.A.locals;let D=["@jupyterlab/application-extension:dirty","@jupyterlab/application-extension:info","@jupyterlab/application-extension:layout","@jupyterlab/application-extension:logo","@jupyterlab/application-extension:main","@jupyterlab/application-extension:move-widget","@jupyterlab/application-extension:notfound","@jupyterlab/application-extension:paths","@jupyterlab/application-extension:property-inspector","@jupyterlab/application-extension:router","@jupyterlab/application-extension:shell","@jupyterlab/application-extension:status","@jupyterlab/application-extension:top-bar","@jupyterlab/application-extension:tree-resolver","@jupyterlab/apputils-extension:announcements","@jupyterlab/apputils-extension:kernel-status","@jupyterlab/apputils-extension:palette-restorer","@jupyterlab/apputils-extension:print","@jupyterlab/apputils-extension:resolver","@jupyterlab/apputils-extension:running-sessions-status","@jupyterlab/apputils-extension:sanitizer","@jupyterlab/apputils-extension:splash","@jupyterlab/apputils-extension:toggle-header","@jupyterlab/apputils-extension:workspaces","@jupyterlab/console-extension:kernel-status","@jupyterlab/docmanager-extension:download","@jupyterlab/docmanager-extension:open-browser-tab","@jupyterlab/docmanager-extension:path-status","@jupyterlab/docmanager-extension:saving-status","@jupyterlab/lsp-extension:plugin","@jupyterlab/tooltip-extension:files","@jupyterlab/tooltip-extension:notebooks","@jupyterlab/services-extension:config-section-manager","@jupyterlab/services-extension:connection-status","@jupyterlab/services-extension:default-drive","@jupyterlab/services-extension:event-manager","@jupyterlab/services-extension:kernel-manager","@jupyterlab/services-extension:kernel-spec-manager","@jupyterlab/services-extension:nbconvert-manager","@jupyterlab/services-extension:session-manager","@jupyterlab/services-extension:setting-manager","@jupyterlab/services-extension:user-manager","@jupyterlab/services-extension:workspace-manager","@jupyterlite/application-extension:share-file"];async function K(e,t){try{let n=(await window._JUPYTERLAB[e].get(t))();return n.__scope__=e,n}catch(n){throw console.warn(`Failed to create module: package: ${e}; module: ${t}`),n}}function P(){return new Promise(e=>{"function"==typeof requestIdleCallback?requestIdleCallback(()=>e(),{timeout:5e3}):setTimeout(e,0)})}async function T(){let e=[],t=[],l=[],p=[],A=[],u=[],c=[],d=[...o.PageConfig.Extension.disabled,...D,...await a.UserDisabledExtensions.list()],h=e=>{let t=e.indexOf(":"),n=-1===t?"":e.slice(0,t);return d.some(t=>t===e||n&&t===n)},y=e=>d.includes(e),j=(e,t)=>{console.warn(`Plugin ${e} does not start with the name of the extension providing it (${t}), which is disabled, so this plugin is disabled too. To keep it enabled, list the plugin ids to disable in disabledExtensions instead of ${t}.`)},f=JSON.parse(o.PageConfig.getOption("federated_extensions")),m=new Set;function C(e){let t;return Array.isArray(t=e.hasOwnProperty("__esModule")?e.default:e)?t:[t]}function E(e,t,n){return{id:e.id,description:e.description,requires:e.requires??[],optional:e.optional??[],provides:e.provides??null,autoStart:e.autoStart,enabled:!n,extension:t.__scope__}}function*g(n){for(let r of C(n)){let o=h(r.id),a=o||y(n.__scope__);a&&!o&&j(r.id,n.__scope__),e.push(E(r,n,a)),a&&t.push(r.id),a||(yield r)}}f.forEach(e=>{let t=y(e.name);e.extension&&(m.add(e.name),t?c.push({name:e.name,module:e.extension}):p.push(K(e.name,e.extension))),e.mimeExtension&&(m.add(e.name),t?c.push({name:e.name,module:e.mimeExtension}):A.push(K(e.name,e.mimeExtension))),e.style&&!t&&u.push(K(e.name,e.style))});let x=[];if(!m.has("@jupyterlab/json-extension"))try{let e=n(84114);for(let t of(e.__scope__="@jupyterlab/json-extension",g(e)))x.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/javascript-extension"))try{let e=n(58050);for(let t of(e.__scope__="@jupyterlab/javascript-extension",g(e)))x.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/pdf-extension"))try{let e=n(87478);for(let t of(e.__scope__="@jupyterlab/pdf-extension",g(e)))x.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/vega5-extension"))try{let e=n(18282);for(let t of(e.__scope__="@jupyterlab/vega5-extension",g(e)))x.push(t)}catch(e){console.error(e)}if((await Promise.allSettled(A)).forEach(e=>{if("fulfilled"===e.status)for(let t of g(e.value))x.push(t);else console.error(e.reason)}),!m.has("@jupyterlab/application-extension"))try{let e=n(62390);for(let t of(e.__scope__="@jupyterlab/application-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/apputils-extension"))try{let e=n(12434);for(let t of(e.__scope__="@jupyterlab/apputils-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/audio-extension"))try{let e=n(75678);for(let t of(e.__scope__="@jupyterlab/audio-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/codemirror-extension"))try{let e=n(77418);for(let t of(e.__scope__="@jupyterlab/codemirror-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/completer-extension"))try{let e=n(61860);for(let t of(e.__scope__="@jupyterlab/completer-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/console-extension"))try{let e=n(75648);for(let t of(e.__scope__="@jupyterlab/console-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/docmanager-extension"))try{let e=n(63026);for(let t of(e.__scope__="@jupyterlab/docmanager-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/imageviewer-extension"))try{let e=n(31584);for(let t of(e.__scope__="@jupyterlab/imageviewer-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/lsp-extension"))try{let e=n(6556);for(let t of(e.__scope__="@jupyterlab/lsp-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/markedparser-extension"))try{let e=n(17682);for(let t of(e.__scope__="@jupyterlab/markedparser-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/markdownviewer-extension"))try{let e=n(38582);for(let t of(e.__scope__="@jupyterlab/markdownviewer-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/mathjax-extension"))try{let e=n(79312);for(let t of(e.__scope__="@jupyterlab/mathjax-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/rendermime-extension"))try{let e=n(30682);for(let t of(e.__scope__="@jupyterlab/rendermime-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/services-extension"))try{let e=n(27314);for(let t of(e.__scope__="@jupyterlab/services-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/shortcuts-extension"))try{let e=n(96067);for(let t of(e.__scope__="@jupyterlab/shortcuts-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/theme-dark-extension"))try{let e=n(83446);for(let t of(e.__scope__="@jupyterlab/theme-dark-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/theme-dark-high-contrast-extension"))try{let e=n(13046);for(let t of(e.__scope__="@jupyterlab/theme-dark-high-contrast-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/theme-light-extension"))try{let e=n(91626);for(let t of(e.__scope__="@jupyterlab/theme-light-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/tooltip-extension"))try{let e=n(81068);for(let t of(e.__scope__="@jupyterlab/tooltip-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/translation-extension"))try{let e=n(67196);for(let t of(e.__scope__="@jupyterlab/translation-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/video-extension"))try{let e=n(15256);for(let t of(e.__scope__="@jupyterlab/video-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlab/ui-components-extension"))try{let e=n(31316);for(let t of(e.__scope__="@jupyterlab/ui-components-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlite/application-extension"))try{let e=n(18121);for(let t of(e.__scope__="@jupyterlite/application-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlite/apputils-extension"))try{let e=n(35981);for(let t of(e.__scope__="@jupyterlite/apputils-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlite/repl-extension"))try{let e=n(81013);for(let t of(e.__scope__="@jupyterlite/repl-extension",g(e)))l.push(t)}catch(e){console.error(e)}if(!m.has("@jupyterlite/services-extension"))try{let e=n(87709);for(let t of(e.__scope__="@jupyterlite/services-extension",g(e)))l.push(t)}catch(e){console.error(e)}(await Promise.allSettled(p)).forEach(e=>{if("fulfilled"===e.status)for(let t of g(e.value))l.push(t);else console.error(e.reason)}),(await Promise.allSettled(u)).filter(({status:e})=>"rejected"===e).forEach(({reason:e})=>{console.error(e)});let b=new s.PluginRegistry;b.registerPlugins(l);let B=n(45615).IServiceManager,_=await b.resolveRequiredService(B),v=new i.Signal({}),w=new r.SingleWidgetApp({pluginRegistry:b,mimeExtensions:x,serviceManager:_,disabled:{matches:t,patterns:d},availablePlugins:e,availablePluginsAdded:v});w.name=o.PageConfig.getOption("appName")||"JupyterLite","true"===(o.PageConfig.getOption("exposeAppInBrowser")||"").toLowerCase()&&(window.jupyterapp=w),await w.start({bubblingKeydown:!0}),await w.restored,(w.allPluginsActivated??Promise.resolve()).then(P).then(async function(){let e=await Promise.allSettled(c.map(e=>K(e.name,e.module))),t=[];return e.forEach(e=>{if("fulfilled"===e.status)try{t.push(...function(e){let t=[];for(let n of C(e))h(n.id)||j(n.id,e.__scope__),t.push(E(n,e,!0));return t}(e.value))}catch(e){console.error(e)}else console.error(e.reason)}),t}).then(e=>{v.emit(e)}).catch(e=>{console.error("Error when loading disabled federated extensions:",e)})}}}]);
//# sourceMappingURL=4083.242ad1e.js.map