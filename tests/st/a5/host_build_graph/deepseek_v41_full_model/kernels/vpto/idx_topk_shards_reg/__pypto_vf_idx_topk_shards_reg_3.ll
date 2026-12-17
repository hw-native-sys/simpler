; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16>, i32)

declare <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.le.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.por.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16>, <128 x i16>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare void @llvm.hivm.mem.bar.vld.vst()

; Function Attrs: nounwind writeonly argmemonly
declare void @llvm.hivm.vscatter.v64s32.v300(<64 x i32>, ptr addrspace(6), <64 x i32>, <256 x i1>) #0

declare <256 x i1> @llvm.hivm.ppack.z(<256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vst.vst()

; Function Attrs: nounwind writeonly argmemonly
declare void @llvm.hivm.vscatter.v128u16.v300(<128 x i16>, ptr addrspace(6), <128 x i16>, <256 x i1>) #0

declare <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_idx_topk_shards_reg_3(ptr addrspace(6) %0, i32 %1, i32 %2) #1 {
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 12800
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 39168
  %6 = getelementptr i16, ptr addrspace(6) %0, i64 78592
  %7 = getelementptr i32, ptr addrspace(6) %0, i64 38656
  %8 = getelementptr i16, ptr addrspace(6) %0, i64 76800
  br label %9

9:                                                ; preds = %aivscope.latch, %3
  %10 = phi i64 [ %126, %aivscope.latch ], [ 0, %3 ]
  %11 = icmp slt i64 %10, 1
  br i1 %11, label %12, label %127

12:                                               ; preds = %9
  %13 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %14 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %15 = sext i32 %1 to i64
  %16 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %17 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 64)
  %18 = extractvalue { <256 x i1>, i32 } %17, 0
  %19 = extractvalue { <256 x i1>, i32 } %17, 1
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %13, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %14, i32 -1, <256 x i1> %13)
  %22 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %14, i32 -2, <256 x i1> %13)
  %23 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %14, i32 -4, <256 x i1> %13)
  %24 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %14, i32 -8, <256 x i1> %13)
  %25 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %14, i32 -16, <256 x i1> %13)
  %26 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %14, i32 -32, <256 x i1> %13)
  %27 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %13, i32 1)
  %28 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2, <256 x i1> %13, i32 1)
  %29 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 4, <256 x i1> %13, i32 1)
  %30 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 8, <256 x i1> %13, i32 1)
  %31 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 16, <256 x i1> %13, i32 1)
  %32 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 32, <256 x i1> %13, i32 1)
  %33 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 63, <256 x i1> %13, i32 1)
  %34 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 127, <256 x i1> %13, i32 1)
  %35 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %21, <64 x i32> %20, <256 x i1> %13)
  %36 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %22, <64 x i32> %20, <256 x i1> %13)
  %37 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %23, <64 x i32> %20, <256 x i1> %13)
  %38 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %24, <64 x i32> %20, <256 x i1> %13)
  %39 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %25, <64 x i32> %20, <256 x i1> %13)
  %40 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %26, <64 x i32> %20, <256 x i1> %13)
  %41 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %14, <64 x i32> %28, <256 x i1> %13)
  %42 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %2, <256 x i1> %13, i32 1)
  %43 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %14, <64 x i32> %29, <256 x i1> %13)
  %44 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %14, <64 x i32> %30, <256 x i1> %13)
  %45 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %14, <64 x i32> %31, <256 x i1> %13)
  %46 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %14, <64 x i32> %32, <256 x i1> %13)
  %47 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %14, <64 x i32> %27, <256 x i1> %13)
  br label %48

48:                                               ; preds = %51, %12
  %49 = phi i64 [ %124, %51 ], [ 0, %12 ]
  %50 = icmp slt i64 %49, %15
  br i1 %50, label %51, label %125

51:                                               ; preds = %48
  %52 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %5, i32 256, i32 0, i32 0)
  %53 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %5, i32 0, i32 0, i32 0)
  %54 = mul i64 %49, 64
  %55 = mul i64 %54, 4
  %56 = getelementptr i8, ptr addrspace(6) %4, i64 %55
  %57 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %56, i32 0, i32 0, i32 0)
  %58 = mul i64 %54, 2
  %59 = getelementptr i8, ptr addrspace(6) %0, i64 %58
  %60 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %59, i32 0, i32 0, i32 0)
  %61 = call <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16> %60, i32 0)
  %62 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %57, <64 x i32> %20, <256 x i1> %13)
  %63 = call <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32> %61, <64 x i32> %34, <256 x i1> %13)
  %64 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %63, <256 x i1> %62, <256 x i1> %13)
  %65 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %61, <64 x i32> %42, <256 x i1> %13)
  %66 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %65, <256 x i1> %64, <256 x i1> %13)
  %67 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %27, <64 x i32> %20, <256 x i1> %66)
  %68 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %67, <64 x i32> %35)
  %69 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %68, <64 x i32> %20, <256 x i1> %47)
  %70 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %67, <64 x i32> %69, <256 x i1> %13)
  %71 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %70, <64 x i32> %36)
  %72 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %71, <64 x i32> %20, <256 x i1> %41)
  %73 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %70, <64 x i32> %72, <256 x i1> %13)
  %74 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %73, <64 x i32> %37)
  %75 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %74, <64 x i32> %20, <256 x i1> %43)
  %76 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %73, <64 x i32> %75, <256 x i1> %13)
  %77 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %76, <64 x i32> %38)
  %78 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %77, <64 x i32> %20, <256 x i1> %44)
  %79 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %76, <64 x i32> %78, <256 x i1> %13)
  %80 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %79, <64 x i32> %39)
  %81 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %80, <64 x i32> %20, <256 x i1> %45)
  %82 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %79, <64 x i32> %81, <256 x i1> %13)
  %83 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %82, <64 x i32> %40)
  %84 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %83, <64 x i32> %20, <256 x i1> %46)
  %85 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %82, <64 x i32> %84, <256 x i1> %13)
  %86 = call <256 x i1> @llvm.hivm.vcmp.gt.u.z.v64i32(<64 x i32> %61, <64 x i32> %42, <256 x i1> %13)
  %87 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %86, <256 x i1> %64, <256 x i1> %13)
  %88 = call <256 x i1> @llvm.hivm.vcmp.le.s.z.v64i32(<64 x i32> %85, <64 x i32> %52, <256 x i1> %13)
  %89 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %66, <256 x i1> %88, <256 x i1> %13)
  %90 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %87, <256 x i1> %89, <256 x i1> %13)
  %91 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %27, <64 x i32> %20, <256 x i1> %90)
  %92 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %91, <64 x i32> %35)
  %93 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %92, <64 x i32> %20, <256 x i1> %47)
  %94 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %91, <64 x i32> %93, <256 x i1> %13)
  %95 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %94, <64 x i32> %36)
  %96 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %95, <64 x i32> %20, <256 x i1> %41)
  %97 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %94, <64 x i32> %96, <256 x i1> %13)
  %98 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %97, <64 x i32> %37)
  %99 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %98, <64 x i32> %20, <256 x i1> %43)
  %100 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %97, <64 x i32> %99, <256 x i1> %13)
  %101 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %100, <64 x i32> %38)
  %102 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %101, <64 x i32> %20, <256 x i1> %44)
  %103 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %100, <64 x i32> %102, <256 x i1> %13)
  %104 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %103, <64 x i32> %39)
  %105 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %104, <64 x i32> %20, <256 x i1> %45)
  %106 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %103, <64 x i32> %105, <256 x i1> %13)
  %107 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %106, <64 x i32> %40)
  %108 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %107, <64 x i32> %20, <256 x i1> %46)
  %109 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %106, <64 x i32> %108, <256 x i1> %13)
  %110 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %109, <64 x i32> %53, <256 x i1> %13)
  %111 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %110, i32 -1, <256 x i1> %13)
  %112 = bitcast <64 x i32> %111 to <128 x i16>
  %113 = call { <128 x i16>, <128 x i16> } @llvm.hivm.vdintlv.v128i16(<128 x i16> %112, <128 x i16> %112)
  %114 = extractvalue { <128 x i16>, <128 x i16> } %113, 0
  %115 = extractvalue { <128 x i16>, <128 x i16> } %113, 1
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %114, ptr addrspace(6) %6, i32 0, i32 1, i32 0, <256 x i1> %16)
  call void @llvm.hivm.mem.bar.vst.vld()
  %116 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %6, i32 0, i32 0, i32 0)
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vscatter.v64s32.v300(<64 x i32> %57, ptr addrspace(6) %7, <64 x i32> %111, <256 x i1> %90)
  %117 = call <256 x i1> @llvm.hivm.ppack.z(<256 x i1> %90, i32 0)
  %118 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %117, <256 x i1> %18, <256 x i1> %16)
  call void @llvm.hivm.mem.bar.vst.vst()
  %119 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %85, <64 x i32> %33)
  %120 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %109, <64 x i32> %33)
  call void @llvm.hivm.vscatter.v128u16.v300(<128 x i16> %60, ptr addrspace(6) %8, <128 x i16> %116, <256 x i1> %118)
  %121 = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %52, <64 x i32> %119, <256 x i1> %13)
  %122 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %53, <64 x i32> %120, <256 x i1> %13)
  %123 = call <64 x i32> @llvm.hivm.vmax.s.x.v64i32(<64 x i32> %121, <64 x i32> %20, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %122, ptr addrspace(6) %5, i32 0, i32 2, i32 0, <256 x i1> %13)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %123, ptr addrspace(6) %5, i32 256, i32 2, i32 0, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vv.all()
  %124 = add i64 %49, 1
  br label %48

125:                                              ; preds = %48
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %125
  %126 = add i64 %10, 1
  br label %9, !llvm.loop !1

127:                                              ; preds = %9
  ret void
}

attributes #0 = { nounwind writeonly argmemonly }
attributes #1 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
