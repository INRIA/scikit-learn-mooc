"use strict";(self.rspackChunk_JUPYTERLAB_CORE_OUTPUT=self.rspackChunk_JUPYTERLAB_CORE_OUTPUT||[]).push([[1168],{98384(e,t,n){var r=n(34942),o=n.n(r),s=n(60278),a=(n.n(s))()(o());a.push([e.id,`/*-----------------------------------------------------------------------------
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
`,"",{version:3,sources:["webpack://./../packages/application-extension/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E;;AAE9E;EACE,gBAAgB;AAClB;;AAEA;EACE,eAAe;AACjB;;AAEA;EACE,aAAa;EACb,mBAAmB;EACnB,cAAc;AAChB;;AAEA;EACE,gBAAgB;EAChB,eAAe;AACjB;;AAEA,4BAA4B;AAC5B;EACE,aAAa;EACb,uCAAuC;EACvC,uCAAuC;EACvC,kBAAkB;EAClB,aAAa;EACb,kBAAkB;EAClB,uBAAuB;AACzB;;AAEA;EACE,eAAe;EACf,kBAAkB;EAClB,cAAc;EACd,4BAA4B;AAC9B;;AAEA;EACE,OAAO;EACP,yBAAyB;AAC3B;;AAEA;EACE,iBAAiB;EACjB,cAAc;EACd,kBAAkB;AACpB;;AAEA;EACE,mBAAmB;EACnB,kBAAkB;AACpB;;AAEA;EACE,aAAa;AACf;;AAEA;EACE,gBAAgB;EAChB,+BAA+B;EAC/B,gBAAgB;AAClB;;AAEA;EACE,+BAA+B;EAC/B,kBAAkB;AACpB;;AAEA,8BAA8B;AAC9B;EACE,gBAAgB;EAChB,UAAU;EACV,eAAe;EACf,iBAAiB;EACjB,+BAA+B;AACjC",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n\n.jp-ClearData-dialog {\n  min-width: 400px;\n}\n\n.jp-ClearData-container {\n  padding: 10px 0;\n}\n\n.jp-ClearData-option {\n  display: flex;\n  align-items: center;\n  margin: 12px 0;\n}\n\n.jp-ClearData-option label {\n  margin-left: 8px;\n  cursor: pointer;\n}\n\n/* Enhanced warning styles */\n.jp-ClearData-warning-box {\n  display: flex;\n  background-color: var(--jp-warn-color1);\n  border: 1px solid var(--jp-warn-color1);\n  border-radius: 4px;\n  padding: 12px;\n  margin: 0 0 16px 0;\n  align-items: flex-start;\n}\n\n.jp-ClearData-warning-icon {\n  font-size: 24px;\n  margin-right: 12px;\n  flex-shrink: 0;\n  color: var(--jp-warn-color0);\n}\n\n.jp-ClearData-warning-text {\n  flex: 1;\n  color: var(--md-grey-900);\n}\n\n.jp-ClearData-warning-title {\n  font-weight: bold;\n  display: block;\n  margin-bottom: 8px;\n}\n\n.jp-ClearData-warning-text ul {\n  margin: 8px 0 4px 0;\n  padding-left: 24px;\n}\n\n.jp-ClearData-warning-text p {\n  margin: 4px 0;\n}\n\n.jp-ClearData-reload-notice {\n  margin-top: 16px;\n  color: var(--jp-ui-font-color2);\n  font-size: 0.9em;\n}\n\n.jp-ClearData-unavailable {\n  color: var(--jp-ui-font-color2);\n  font-style: italic;\n}\n\n/* About dialog version list */\n.jp-About-versionList {\n  list-style: none;\n  padding: 0;\n  margin: 4px 0 0;\n  font-size: 0.85em;\n  color: var(--jp-ui-font-color2);\n}\n"],sourceRoot:""}]),n.d(t,{},{A:a})},29396(e,t,n){var r=n(34942),o=n.n(r),s=n(60278),a=(n.n(s))()(o());a.push([e.id,`/*-----------------------------------------------------------------------------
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
`,"",{version:3,sources:["webpack://./../packages/apputils-extension/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E;;AAE9E;EACE,aAAa;EACb,mBAAmB;EACnB,uBAAuB;AACzB;;AAEA;EACE,kBAAkB;EAClB,aAAa;EACb,mBAAmB;EACnB,uBAAuB;AACzB;;AAEA;;;;;EAKE,WAAW;EACX,YAAY;AACd;;AAEA,kBAAkB;AAClB;EACE,wBAAwB;EACxB,kCAAkC;EAClC,6BAA6B;AAC/B;;AAEA;EACE,aAAa;AACf;;AAEA;EACE,aAAa;AACf;;AAEA;EACE;IACE,uBAAuB;EACzB;EACA;IACE,yBAAyB;EAC3B;AACF;;AAEA,kBAAkB;AAClB;EACE,+BAA+B;AACjC;;AAEA,gBAAgB;AAChB;EACE,6BAA6B;AAC/B;;AAEA;;mCAEmC;;AAEnC,eAAe;AACf;EACE,aAAa;EACb,mBAAmB;EACnB,uBAAuB;EACvB,QAAQ;AACV;;AAEA;EACE,UAAU;EACV,WAAW;EACX,kBAAkB;EAClB,wCAAwC;EACxC,0CAA0C;AAC5C;;AAEA;EACE,uBAAuB;AACzB;;AAEA;EACE,uBAAuB;AACzB;;AAEA;EACE,UAAU;EACV,WAAW;AACb;;AAEA;EACE;;;IAGE,mBAAmB;IACnB,YAAY;EACd;EACA;IACE,mBAAmB;IACnB,UAAU;EACZ;AACF;;AAEA;EACE,+BAA+B;AACjC;;AAEA;EACE,6BAA6B;AAC/B;;AAEA;EACE,6BAA6B;AAC/B;;AAEA;EACE,gBAAgB;EAChB,YAAY;AACd",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n\n.jp-KernelStatus {\n  display: flex;\n  align-items: center;\n  justify-content: center;\n}\n\n.jp-KernelStatus-icon-container {\n  position: relative;\n  display: flex;\n  align-items: center;\n  justify-content: center;\n}\n\n.jp-KernelStatus-spinner,\n.jp-KernelStatus-success,\n.jp-KernelStatus-error,\n.jp-KernelStatus-none,\n.jp-KernelStatus svg {\n  width: 16px;\n  height: 16px;\n}\n\n/* Loading state */\n.jp-KernelStatus-spinner {\n  transform-origin: center;\n  animation: spin 1s linear infinite;\n  color: var(--jp-brand-color1);\n}\n\n.jp-KernelStatus-spinner-track {\n  opacity: 0.25;\n}\n\n.jp-KernelStatus-spinner-path {\n  opacity: 0.75;\n}\n\n@keyframes spin {\n  from {\n    transform: rotate(0deg);\n  }\n  to {\n    transform: rotate(360deg);\n  }\n}\n\n/* Success state */\n.jp-KernelStatus-success {\n  color: var(--jp-success-color1);\n}\n\n/* Error state */\n.jp-KernelStatus-error {\n  color: var(--jp-error-color1);\n}\n\n/* No kernel state (e.g. after a shutdown) uses JupyterLab's circleEmptyIcon,\n   which is already a muted, theme-aware ring (via its `jp-icon3` class), so no\n   color override is needed here. */\n\n/* Busy state */\n.jp-KernelStatus-busy {\n  display: flex;\n  align-items: center;\n  justify-content: center;\n  gap: 2px;\n}\n\n.jp-KernelStatus-busy-dot {\n  width: 6px;\n  height: 6px;\n  border-radius: 50%;\n  background-color: var(--jp-brand-color1);\n  animation: pulse 1.4s infinite ease-in-out;\n}\n\n.jp-KernelStatus-busy-dot:nth-child(1) {\n  animation-delay: -0.32s;\n}\n\n.jp-KernelStatus-busy-dot:nth-child(2) {\n  animation-delay: -0.16s;\n}\n\n.jp-KernelStatus .jp-KernelStatus-busy-dot {\n  width: 4px;\n  height: 4px;\n}\n\n@keyframes pulse {\n  0%,\n  80%,\n  100% {\n    transform: scale(0);\n    opacity: 0.5;\n  }\n  40% {\n    transform: scale(1);\n    opacity: 1;\n  }\n}\n\n.jp-KernelStatus-idle .jp-KernelStatus-text {\n  color: var(--jp-success-color1);\n}\n\n.jp-KernelStatus-busy .jp-KernelStatus-text {\n  color: var(--jp-brand-color1);\n}\n\n.jp-KernelStatus-error .jp-KernelStatus-text {\n  color: var(--jp-error-color1);\n}\n\n.jp-KernelStatus-widget {\n  padding: 2px 8px;\n  height: 24px;\n}\n"],sourceRoot:""}]),n.d(t,{},{A:a})},95996(e,t,n){var r=n(34942),o=n.n(r),s=n(60278),a=(n.n(s))()(o());a.push([e.id,`/*-----------------------------------------------------------------------------
| Copyright (c) Jupyter Development Team.
| Distributed under the terms of the Modified BSD License.
|----------------------------------------------------------------------------*/
`,"",{version:3,sources:["webpack://./../packages/apputils/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n"],sourceRoot:""}]),n.d(t,{},{A:a})},55942(e,t,n){var r=n(34942),o=n.n(r),s=n(60278),a=(n.n(s))()(o());a.push([e.id,`/*-----------------------------------------------------------------------------
| Copyright (c) Jupyter Development Team.
| Distributed under the terms of the Modified BSD License.
|----------------------------------------------------------------------------*/
`,"",{version:3,sources:["webpack://./../packages/notebook-application-extension/style/base.css"],names:[],mappings:"AAAA;;;8EAG8E",sourcesContent:["/*-----------------------------------------------------------------------------\n| Copyright (c) Jupyter Development Team.\n| Distributed under the terms of the Modified BSD License.\n|----------------------------------------------------------------------------*/\n"],sourceRoot:""}]),n.d(t,{},{A:a})},16863(e,t,n){n.d(t,{main:()=>D});var r=n(57446),o=n(65080),s=n(28949),a=n(84071),i=n(76409);n(19894),n(89277),n(59344),n(47568),n(20550),n(14640),n(2645),n(66156),n(71462),n(48175),n(5207),n(42442),n(50301),n(92045),n(93712),n(88551),n(58119),n(7939),n(71670),n(66029),n(88055),n(85317),n(69471),n(17704),n(98419),n(39601),n(63562),n(38257),n(26021),n(53555),n(91749),n(738),n(89821),n(45536),n(93992),n(99713),n(59158),n(21462),n(43684),n(313),n(41315),n(28114),n(52400),n(66009);var l=n(95292),p=n.n(l),c=n(49893),A=n.n(c),u=n(9383),h=n.n(u),f=n(56884),y=n.n(f),d=n(99088),j=n.n(d),x=n(27997),_=n.n(x),b=n(98384),m={};m.styleTagTransform=_(),m.setAttributes=y(),m.insert=h().bind(null,"head"),m.domAPI=A(),m.insertStyleElement=j(),p()(b.A,m),b.A&&b.A.locals&&b.A.locals;var g=n(95996),C={};C.styleTagTransform=_(),C.setAttributes=y(),C.insert=h().bind(null,"head"),C.domAPI=A(),C.insertStyleElement=j(),p()(g.A,C),g.A&&g.A.locals&&g.A.locals;var E=n(29396),B={};B.styleTagTransform=_(),B.setAttributes=y(),B.insert=h().bind(null,"head"),B.domAPI=A(),B.insertStyleElement=j(),p()(E.A,B),E.A&&E.A.locals&&E.A.locals;var v=n(55942),w={};w.styleTagTransform=_(),w.setAttributes=y(),w.insert=h().bind(null,"head"),w.domAPI=A(),w.insertStyleElement=j(),p()(v.A,w),v.A&&v.A.locals&&v.A.locals;let k=["@jupyterlab/application-extension:logo","@jupyterlab/application-extension:main","@jupyterlab/application-extension:tree-resolver","@jupyterlab/application-extension:router","@jupyterlab/apputils-extension:licenses-client","@jupyterlab/apputils-extension:announcements","@jupyterlab/apputils-extension:resolver","@jupyterlab/docmanager-extension:download","@jupyterlab/filebrowser-extension:download","@jupyterlab/filebrowser-extension:share-file","@jupyterlab/help-extension:about","@jupyterlab/lsp-extension:plugin","@jupyterlab/services-extension:config-section-manager","@jupyterlab/services-extension:connection-status","@jupyterlab/services-extension:default-drive","@jupyterlab/services-extension:event-manager","@jupyterlab/services-extension:kernel-manager","@jupyterlab/services-extension:kernel-spec-manager","@jupyterlab/services-extension:nbconvert-manager","@jupyterlab/services-extension:session-manager","@jupyterlab/services-extension:setting-manager","@jupyterlab/services-extension:user-manager","@jupyterlab/services-extension:workspace-manager","@jupyterlite/notebook-application-extension:logo","@jupyterlite/notebook-application-extension:notify-commands"];async function S(e,t){try{let n=(await window._JUPYTERLAB[e].get(t))();return n.__scope__=e,n}catch(n){throw console.warn(`Failed to create module: package: ${e}; module: ${t}`),n}}function K(){return new Promise(e=>{"function"==typeof requestIdleCallback?requestIdleCallback(()=>e(),{timeout:5e3}):setTimeout(e,0)})}async function D(){let e=[],t=[],l=[],p=[],c=[],A=[],u=[],h=[...o.PageConfig.Extension.disabled,...k,...await s.UserDisabledExtensions.list()],f=e=>{let t=e.indexOf(":"),n=-1===t?"":e.slice(0,t);return h.some(t=>t===e||n&&t===n)},y=e=>h.includes(e),d=(e,t)=>{console.warn(`Plugin ${e} does not start with the name of the extension providing it (${t}), which is disabled, so this plugin is disabled too. To keep it enabled, list the plugin ids to disable in disabledExtensions instead of ${t}.`)},j=JSON.parse(o.PageConfig.getOption("federated_extensions")),x=new Set;function _(e){let t;return Array.isArray(t=e.hasOwnProperty("__esModule")?e.default:e)?t:[t]}function b(e,t,n){return{id:e.id,description:e.description,requires:e.requires??[],optional:e.optional??[],provides:e.provides??null,autoStart:e.autoStart,enabled:!n,extension:t.__scope__}}function*m(n){for(let r of _(n)){let o=f(r.id),s=o||y(n.__scope__);s&&!o&&d(r.id,n.__scope__),e.push(b(r,n,s)),s&&t.push(r.id),s||(yield r)}}j.forEach(e=>{let t=y(e.name);e.extension&&(x.add(e.name),t?u.push({name:e.name,module:e.extension}):p.push(S(e.name,e.extension))),e.mimeExtension&&(x.add(e.name),t?u.push({name:e.name,module:e.mimeExtension}):c.push(S(e.name,e.mimeExtension))),e.style&&!t&&A.push(S(e.name,e.style))});let g=[];if(!x.has("@jupyterlab/json-extension"))try{let e=n(84114);for(let t of(e.__scope__="@jupyterlab/json-extension",m(e)))g.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/javascript-extension"))try{let e=n(58050);for(let t of(e.__scope__="@jupyterlab/javascript-extension",m(e)))g.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/mermaid-extension"))try{let e=n(9675);for(let t of(e.__scope__="@jupyterlab/mermaid-extension",m(e)))g.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/pdf-extension"))try{let e=n(87478);for(let t of(e.__scope__="@jupyterlab/pdf-extension",m(e)))g.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/vega5-extension"))try{let e=n(18282);for(let t of(e.__scope__="@jupyterlab/vega5-extension",m(e)))g.push(t)}catch(e){console.error(e)}if((await Promise.allSettled(c)).forEach(e=>{if("fulfilled"===e.status)for(let t of m(e.value))g.push(t);else console.error(e.reason)}),!x.has("@jupyterlab/application-extension"))try{let e=n(62390);for(let t of(e.__scope__="@jupyterlab/application-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/apputils-extension"))try{let e=n(12434);for(let t of(e.__scope__="@jupyterlab/apputils-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/audio-extension"))try{let e=n(75678);for(let t of(e.__scope__="@jupyterlab/audio-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/cell-toolbar-extension"))try{let e=n(32810);for(let t of(e.__scope__="@jupyterlab/cell-toolbar-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/celltags-extension"))try{let e=n(2670);for(let t of(e.__scope__="@jupyterlab/celltags-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/codemirror-extension"))try{let e=n(77418);for(let t of(e.__scope__="@jupyterlab/codemirror-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/completer-extension"))try{let e=n(61860);for(let t of(e.__scope__="@jupyterlab/completer-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/console-extension"))try{let e=n(75648);for(let t of(e.__scope__="@jupyterlab/console-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/csvviewer-extension"))try{let e=n(27778);for(let t of(e.__scope__="@jupyterlab/csvviewer-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/docmanager-extension"))try{let e=n(63026);for(let t of(e.__scope__="@jupyterlab/docmanager-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/documentsearch-extension"))try{let e=n(70066);for(let t of(e.__scope__="@jupyterlab/documentsearch-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/extensionmanager-extension"))try{let e=n(45898);for(let t of(e.__scope__="@jupyterlab/extensionmanager-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/filebrowser-extension"))try{let e=n(20102);for(let t of(e.__scope__="@jupyterlab/filebrowser-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/fileeditor-extension"))try{let e=n(13258);for(let t of(e.__scope__="@jupyterlab/fileeditor-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/help-extension"))try{let e=n(49906);for(let t of(e.__scope__="@jupyterlab/help-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/htmlviewer-extension"))try{let e=n(5118);for(let t of(e.__scope__="@jupyterlab/htmlviewer-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/imageviewer-extension"))try{let e=n(31584);for(let t of(e.__scope__="@jupyterlab/imageviewer-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/inspector-extension"))try{let e=n(70868);for(let t of(e.__scope__="@jupyterlab/inspector-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/launcher-extension"))try{let e=n(52394);for(let t of(e.__scope__="@jupyterlab/launcher-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/logconsole-extension"))try{let e=n(57038);for(let t of(e.__scope__="@jupyterlab/logconsole-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/lsp-extension"))try{let e=n(6556);for(let t of(e.__scope__="@jupyterlab/lsp-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/mainmenu-extension"))try{let e=n(19770);for(let t of(e.__scope__="@jupyterlab/mainmenu-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/markdownviewer-extension"))try{let e=n(38582);for(let t of(e.__scope__="@jupyterlab/markdownviewer-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/markedparser-extension"))try{let e=n(17682);for(let t of(e.__scope__="@jupyterlab/markedparser-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/mathjax-extension"))try{let e=n(79312);for(let t of(e.__scope__="@jupyterlab/mathjax-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/mermaid-extension"))try{let e=n(80848);for(let t of(e.__scope__="@jupyterlab/mermaid-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/metadataform-extension"))try{let e=n(69874);for(let t of(e.__scope__="@jupyterlab/metadataform-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/notebook-extension"))try{let e=n(97950);for(let t of(e.__scope__="@jupyterlab/notebook-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/rendermime-extension"))try{let e=n(30682);for(let t of(e.__scope__="@jupyterlab/rendermime-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/running-extension"))try{let e=n(97160);for(let t of(e.__scope__="@jupyterlab/running-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/services-extension"))try{let e=n(27314);for(let t of(e.__scope__="@jupyterlab/services-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/settingeditor-extension"))try{let e=n(36680);for(let t of(e.__scope__="@jupyterlab/settingeditor-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/shortcuts-extension"))try{let e=n(96067);for(let t of(e.__scope__="@jupyterlab/shortcuts-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/statusbar-extension"))try{let e=n(31100);for(let t of(e.__scope__="@jupyterlab/statusbar-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/terminal-extension"))try{let e=n(70582);for(let t of(e.__scope__="@jupyterlab/terminal-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/theme-dark-extension"))try{let e=n(83446);for(let t of(e.__scope__="@jupyterlab/theme-dark-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/theme-dark-high-contrast-extension"))try{let e=n(13046);for(let t of(e.__scope__="@jupyterlab/theme-dark-high-contrast-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/theme-light-extension"))try{let e=n(91626);for(let t of(e.__scope__="@jupyterlab/theme-light-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/toc-extension"))try{let e=n(51988);for(let t of(e.__scope__="@jupyterlab/toc-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/tooltip-extension"))try{let e=n(81068);for(let t of(e.__scope__="@jupyterlab/tooltip-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/translation-extension"))try{let e=n(67196);for(let t of(e.__scope__="@jupyterlab/translation-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/ui-components-extension"))try{let e=n(31316);for(let t of(e.__scope__="@jupyterlab/ui-components-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/video-extension"))try{let e=n(15256);for(let t of(e.__scope__="@jupyterlab/video-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlab/workspaces-extension"))try{let e=n(7578);for(let t of(e.__scope__="@jupyterlab/workspaces-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlite/application-extension"))try{let e=n(18121);for(let t of(e.__scope__="@jupyterlite/application-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlite/apputils-extension"))try{let e=n(35981);for(let t of(e.__scope__="@jupyterlite/apputils-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlite/notebook-application-extension"))try{let e=n(84557);for(let t of(e.__scope__="@jupyterlite/notebook-application-extension",m(e)))l.push(t)}catch(e){console.error(e)}if(!x.has("@jupyterlite/services-extension"))try{let e=n(87709);for(let t of(e.__scope__="@jupyterlite/services-extension",m(e)))l.push(t)}catch(e){console.error(e)}(await Promise.allSettled(p)).forEach(e=>{if("fulfilled"===e.status)for(let t of m(e.value))l.push(t);else console.error(e.reason)}),(await Promise.allSettled(A)).filter(({status:e})=>"rejected"===e).forEach(({reason:e})=>{console.error(e)});let C=new a.PluginRegistry;C.registerPlugins(l);let E=n(45615).IServiceManager,B=await C.resolveRequiredService(E),v=new i.Signal({}),w=new r.JupyterLab({pluginRegistry:C,mimeExtensions:g,serviceManager:B,disabled:{matches:t,patterns:h},availablePlugins:e,availablePluginsAdded:v});w.name=o.PageConfig.getOption("appName")||"JupyterLite","true"===(o.PageConfig.getOption("exposeAppInBrowser")||"").toLowerCase()&&(window.jupyterapp=w),await w.start({bubblingKeydown:!0}),await w.restored,(w.allPluginsActivated??Promise.resolve()).then(K).then(async function(){let e=await Promise.allSettled(u.map(e=>S(e.name,e.module))),t=[];return e.forEach(e=>{if("fulfilled"===e.status)try{t.push(...function(e){let t=[];for(let n of _(e))f(n.id)||d(n.id,e.__scope__),t.push(b(n,e,!0));return t}(e.value))}catch(e){console.error(e)}else console.error(e.reason)}),t}).then(e=>{v.emit(e)}).catch(e=>{console.error("Error when loading disabled federated extensions:",e)})}},91125(e){e.exports="data:image/svg+xml;utf8,<svg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 11 11%27><path d=%27M2.5 8.5 L5.5 2.5 L8.5 8.5 Z%27 fill=%27black%27/></svg>"}}]);
//# sourceMappingURL=1168.367a09a.js.map